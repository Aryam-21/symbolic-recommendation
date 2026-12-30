"""Mining, model compilation and atomic promotion methods."""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import random
import signal
import threading
import time
from collections import Counter, OrderedDict
from contextlib import contextmanager

from ..app.async_mining import MiningSnapshot
from ..app.reasoner import IsolatedPeTTaChainer
from ..core.ctv_calibration import DEFAULT_EVIDENCE_K as CTV_EVIDENCE_K_DEFAULT
from ..core.symbolic import QuantileNumericEvidence
from ..features.llm_workspace import LLM_NUMERIC_FEATURES
from .conditional_model import (
    ConditionalMiningConfig, FpMinerUnary,
)
from .petta_calibration import calibrate_point_rules, update_point_rules
from .petta_pair_calibration import PairCalibrationWorkspace
from .petta_conditional_mining import mine_petta_conditional_patterns
from .retention import retain_complete_units
from .rule_parser import (
    FEATURES, POSITIVE, parse_rules,
)


@contextmanager
def _deferred_interrupts():
    """Hold Ctrl+C and termination requests until the block has finished."""
    if threading.current_thread() is not threading.main_thread():
        # Python runs signal handlers on the main thread only.
        yield
        return
    received=[]; previous={}
    def hold(number,_frame):
        received.append(number)
    try:
        for number in (signal.SIGTERM,signal.SIGINT):
            handler=signal.getsignal(number)
            if callable(handler):
                previous[number]=handler
                signal.signal(number,hold)
        yield
    finally:
        for number,handler in previous.items():
            signal.signal(number,handler)
        if received:
            previous[received[0]](received[0],None)


def make_model_lifecycle_mixin(
    *,
    BACKGROUND_MINING_BUILD_MODE,
    BACKGROUND_MODEL_FIELDS,
    CONDITIONAL_LLM_CONTEXT_PREDICATES,
    FEATURE_PROFILES,
    INTERACTION_PAIRS,
    INTERACTION_TRIPLES,
    LIVE_NEGATIVE_RULE_SOURCES,
    LLM_PAIR_PREDICATES,
    MINER_LOCK,
    MINING_WORKSPACE_MODE,
    MINING_WORKSPACE_SCHEMA_VERSION,
    NUMERIC_PAIR_EVIDENCE,
    PAIR_CATEGORICAL_SIDE_FAMILIES,
    PAIR_CATEGORICAL_SIDE_PREDICATES,
    PAIR_EVIDENCE_ALIASES,
    PAIR_FEATURES,
    PAIR_FEATURE_PROFILES,
    PAIR_INTERACTIONS,
    PAIR_ORDERS,
    PAIR_REDUNDANT_INTEREST,
    PAIR_STABLE_DOMINANCE_SOURCES,
    RELATIONAL_PROOF_FIELDS,
    SERVING_MODEL_SCHEMA,
    SERVING_MODEL_SCHEMA_LEGACY,
    _pair_feature_execution_plan,
):
    class ModelLifecycleMixin:
        @staticmethod
        def _mining_workspace_plan(kind,selected_features,depth,case_policy):
            """Return the stable identity of one exact AtomSpace projection."""
            return json.dumps({
                "schema":MINING_WORKSPACE_SCHEMA_VERSION,
                "kind":str(kind),
                "features":list(selected_features),
                "depth":int(depth),
                "case_policy":str(case_policy),
            },sort_keys=True,separators=(",",":"),ensure_ascii=True)

        def _retained_mining_population(self):
            """Freeze the newest complete causal units used by every miner stage.

            A source impression is atomic.  Records without an impression are
            already closed singleton interactions and receive a stable event unit.
            The returned source indices remain unchanged when the window appends,
            which preserves exact delta case identities until a unit expires.
            """
            records=[]
            for event_index,event in enumerate(self.data.get("events",[])):
                impression=event.get("impression")
                unit=(f"impression:{impression}" if impression
                      else f"event:{event_index}")
                records.append((unit,(event_index,event)))
            return retain_complete_units(
                records,
                max_units=int(self.config["mining_retention_max_units"]),
                max_cases=int(self.config["mining_retention_max_cases"]),
            )

        def _prune_mining_workspace_cache(self):
            """Best-effort cleanup after a complete rule snapshot is usable."""
            try:
                with MINER_LOCK:
                    removed=self._mining_workspaces.prune(
                        keep=self._active_mining_workspace_plans
                    )
                    support_removed=self._incremental_fpminer.prune(
                        keep=self._active_mining_workspace_plans
                    )
                return {"removed":list(removed),
                        "support_removed":list(support_removed),"error":None}
            except Exception as exc:
                # Cache maintenance must never roll back a scorer that compiled
                # successfully. A failed clear is marked dirty by the cache and the
                # next synchronization will rebuild that space before trusting it.
                return {
                    "removed":[],
                    "support_removed":[],
                    "error":f"{type(exc).__name__}: {exc}"[:1000],
                }

        def _mine_incremental_workspace(
            self, synced, *, plan, cases, features, depth, min_support,
            retention_units, retention_audit, workspace_kind,
        ):
            """Mine one synced space and release a rejected non-active stage."""
            try:
                return self._incremental_fpminer.mine(
                    plan=plan,full_space=synced.space,cases=cases,
                    features=features,depth=depth,min_support=min_support,
                    evidence_k=float(self.config["ctv_evidence_k"]),
                    retention_units=retention_units,
                    retention_audit=retention_audit,
                )
            except BaseException as exc:
                # Active spaces remain aligned with the last usable scorer and can
                # safely retry a failed transactional support update. A new or
                # otherwise non-active stage has no usable support snapshot, so it
                # must not consume a workspace-cache slot after rejection.
                if plan not in self._active_mining_workspace_plans:
                    try:
                        self._mining_workspaces.rollback(synced)
                    except BaseException as rollback_exc:
                        if hasattr(exc,"add_note"):
                            exc.add_note(
                                f"failed to roll back rejected {workspace_kind} "
                                "mining workspace: "
                                f"{type(rollback_exc).__name__}: {rollback_exc}"
                            )
                raise

        def _mining_event_cases(self,indexed_events=None):
            """Sample point cases while retaining their append-stable source IDs."""
            indexed=(list(indexed_events) if indexed_events is not None else
                     list(enumerate(self.data["events"])))
            ratio=int(self.config["negative_ratio"])
            if ratio<=0 or not any(event.get("impression")
                                   for _index,event in indexed):
                return [(f"point_case_{index}",event) for index,event in indexed]
            groups={}
            for index,event in indexed:
                key=event.get("impression") or f'live_{event.get("user","unknown")}'
                groups.setdefault(str(key),[]).append((index,event))
            selected=set()
            for key,items in groups.items():
                positives=[item for item in items if item[1].get("action") in POSITIVE]
                negatives=[item for item in items if item[1].get("action") not in POSITIVE]
                selected.update(index for index,_event in positives)
                if not positives:
                    # Logged MIND impressions without a click remain excluded by
                    # the historical click-conditioned sampler.  A newly observed
                    # live impression is different: dropping its only skip would
                    # make the online outcome visible to calibration but invisible
                    # to fpMiner discovery.  Retain the first bounded negatives so
                    # later appends cannot replace an earlier selected case and
                    # force the incremental workspace to rebuild.
                    is_online_live=(key.startswith("live_") and any(
                        index>=self._offline_event_count for index,_event in items
                    ))
                    if is_online_live and negatives:
                        online_negatives=[
                            item for item in negatives
                            if item[0]>=self._offline_event_count
                        ]
                        selected.update(
                            index for index,_event in online_negatives[:ratio]
                        )
                    continue
                if not negatives: continue
                count=min(len(negatives),ratio*len(positives))
                stable=f'{self.config["random_seed"]}:{key}'.encode()
                local=random.Random(int.from_bytes(hashlib.sha256(stable).digest()[:8],"big"))
                selected.update(index for index,_event in local.sample(negatives,count))
            return [(f"point_case_{index}",event)
                    for index,event in indexed if index in selected]

        def _online_negative_sampling_audit(self,training_cases,indexed_events=None):
            """Describe bounded live-negative retention in a mining snapshot."""
            retained_indices={
                int(case_id.rsplit("_",1)[-1]) for case_id,_event in training_cases
            }
            groups={}
            indexed=(list(indexed_events) if indexed_events is not None else
                     list(enumerate(self.data["events"])))
            for index,event in indexed:
                key=event.get("impression") or f'live_{event.get("user","unknown")}'
                groups.setdefault(str(key),[]).append((index,event))
            eligible=set()
            for key,items in groups.items():
                if (not key.startswith("live_")
                        or not any(index>=self._offline_event_count
                                   for index,_event in items)
                        or any(event.get("action") in POSITIVE
                               for _index,event in items)):
                    continue
                eligible.update(
                    index for index,event in items
                    if (index>=self._offline_event_count
                        and event.get("action") not in POSITIVE)
                )
            return {
                "policy":"first_observed_append_stable",
                "cap_per_all_negative_live_impression":int(
                    self.config["negative_ratio"]
                ),
                "eligible":len(eligible),
                "retained":len(eligible & retained_indices),
            }

        @staticmethod
        def _relative_value(left, right, order):
            """Encode a comparison without exposing either training outcome."""
            left=str(left or "unknown"); right=str(right or "unknown")
            if left==right: return "equal"
            ranks={value:index for index,value in enumerate(order)}
            if left not in ranks and right not in ranks: return "incomparable"
            if left not in ranks: return "right_known"
            if right not in ranks: return "left_known"
            return "left" if ranks[left]>ranks[right] else "right"

        @staticmethod
        def _relative_numeric_value(left, right):
            """Bound a numeric comparison to six stable symbolic outcomes."""
            def finite(value):
                try:
                    number=float(value)
                except (TypeError,ValueError):
                    return None
                return number if math.isfinite(number) else None
            left_number=finite(left); right_number=finite(right)
            if left_number is None and right_number is None: return "unknown"
            if left_number is None: return "right_known"
            if right_number is None: return "left_known"
            if math.isclose(left_number,right_number,rel_tol=1e-12,abs_tol=1e-12):
                return "equal"
            return "left" if left_number>right_number else "right"

        @staticmethod
        def _numeric_missing(value):
            """Return whether numeric observation is absent or non-finite."""
            if value is None or isinstance(value,bool): return True
            try: number=float(value)
            except (TypeError,ValueError,OverflowError): return True
            return not math.isfinite(number)

        def _pair_features(self,left_attrs,right_attrs,left_article,right_article,
                           needed=None):
            """Project one ordered candidate pair into champion predicates."""
            needed=frozenset(needed) if needed is not None else None
            wants=lambda predicate: needed is None or predicate in needed
            plan=_pair_feature_execution_plan(needed)
            attrs={}
            left_scope=left_attrs.get("history_size_bucket","unknown")
            right_scope=right_attrs.get("history_size_bucket","unknown")
            # This is a context shared by both pair orientations, not an identity
            # or outcome. Unary support is neutral; only a mined conjunction can
            # establish that a preference depends on the amount of prior history.
            if wants("pair_history_scope"):
                attrs["pair_history_scope"]=(
                    left_scope if left_scope==right_scope else "unknown"
                )
            for output,source in plan["ordered"]:
                if source in left_attrs or source in right_attrs:
                    attrs[output]=self._relative_value(
                        left_attrs.get(source),right_attrs.get(source),PAIR_ORDERS[source]
                    )
            for output,source in plan["direct_numeric"]:
                attrs[output]=self._relative_numeric_value(
                    left_attrs.get(source),right_attrs.get(source)
                )
            for output,source in plan["llm"]:
                if (self._numeric_missing(left_attrs.get(source))
                        or self._numeric_missing(right_attrs.get(source))):
                    attrs[output]="incomparable"
                    continue
                attrs[output]=self._relative_numeric_value(
                    left_attrs.get(source),right_attrs.get(source)
                )
            for source,predicate in plan["quantile"]:
                if (self._numeric_missing(left_attrs.get(source))
                        or self._numeric_missing(right_attrs.get(source))):
                    # Annotation absence is not directional evidence. This is
                    # stricter than the generic encoder's useful left_known /
                    # right_known states because LLM coverage may be budget- or
                    # provider-dependent and must never decide the ranking.
                    attrs[predicate]="incomparable"
                    continue
                encoder=self._numeric_pair_encoders.get(source)
                if encoder is not None:
                    attrs[predicate]=encoder.encode_pair(
                        left_attrs.get(source),right_attrs.get(source)
                    )
            left_topic=str(left_article.get("topic","unknown"))
            right_topic=str(right_article.get("topic","unknown"))
            left_subcategory=str(left_article.get("subcategory","unknown"))
            right_subcategory=str(right_article.get("subcategory","unknown"))
            if wants("pair_same_topic"):
                attrs["pair_same_topic"]=(
                    "same" if left_topic==right_topic else "different"
                )
            if wants("pair_same_subcategory"):
                attrs["pair_same_subcategory"]=(
                    "same" if left_subcategory==right_subcategory else "different"
                )
            return attrs

        def _bounded_pair_features(self,attrs):
            bounded={}
            for predicate,value in attrs.items():
                allowed=self._pair_feature_vocabulary.get(predicate)
                if allowed:
                    if value in allowed:
                        bounded[predicate]=value
                    else:
                        bounded[predicate]="other"
            return bounded

        def _fit_pair_numeric_encoders(self,indexed_events=None):
            """Freeze dataset-scale-free numeric symbols from training facts only."""
            active_profile=set(PAIR_FEATURE_PROFILES[
                self.config["pair_feature_profile"]
            ])
            enabled={
                source:predicate for source,predicate in NUMERIC_PAIR_EVIDENCE.items()
                if predicate in active_profile
            }
            if not enabled:
                self._numeric_pair_encoders={}
                return
            groups={}
            indexed=(list(indexed_events) if indexed_events is not None else
                     list(enumerate(self.data.get("events",[]))))
            for _event_index,event in indexed:
                impression=event.get("impression")
                if impression: groups.setdefault(str(impression),[]).append(event)
            values={source:[] for source in enabled}
            pairs={source:[] for source in enabled}
            pair_weights={source:[] for source in enabled}

            def finite(value):
                if value is None or isinstance(value,bool): return None
                try: number=float(value)
                except (TypeError,ValueError,OverflowError): return None
                return number if math.isfinite(number) else None

            for events in groups.values():
                contextual=[(event,self.event_features(event)) for event in events]
                for _event,attrs in contextual:
                    for source in values: values[source].append(attrs.get(source))
                # Magnitude bins are a label-free representation choice: use all
                # unordered candidates in the logged slate, never click-vs-skip
                # membership. Per-feature, each impression contributes total
                # mass one, preventing large slates from defining every cut.
                for source in pairs:
                    candidates=[finite(attrs.get(source)) for _event,attrs in contextual]
                    complete=[
                        (left,right)
                        for left_index,left in enumerate(candidates)
                        if left is not None
                        for right in candidates[left_index+1:]
                        if right is not None and left != right
                    ]
                    if not complete: continue
                    weight=1.0/len(complete)
                    pairs[source].extend(complete)
                    pair_weights[source].extend([weight]*len(complete))
            bins=int(self.config["pair_numeric_bins"])
            self._numeric_pair_encoders={
                source:QuantileNumericEvidence.fit(
                    source,values[source],pairs[source],
                    training_pair_weights=pair_weights[source],bins=bins
                )
                for source in enabled
            }

        @staticmethod
        def _pair_mining_case_id(impression,left_event_index,right_event_index):
            """Name an oriented pair by its stable source events, not batch order."""
            signature=json.dumps({
                "schema":MINING_WORKSPACE_SCHEMA_VERSION,
                "impression":str(impression),
                "left_event_index":int(left_event_index),
                "right_event_index":int(right_event_index),
            },sort_keys=True,separators=(",",":"),ensure_ascii=True)
            digest=hashlib.sha256(signature.encode("utf-8")).hexdigest()[:32]
            return f"pair_case_{digest}"

        def _pair_training_cases(self,negative_ratio=None,indexed_events=None):
            """Create orientation-balanced clicked-vs-exposed pair cases.

            ``search_weight`` gives every closed impression total mass one.  This
            aligns target-aware discovery with the benchmark's macro-per-impression
            AUC even when impressions have very different slate sizes.  The legacy
            fpMiner path consumes raw cases.  Final CTV estimation always revisits
            the complete retained pair population; ``pair_ctv_mode`` determines
            whether those rows are counted directly or normalized by impression.
            """
            groups={}
            indexed=(list(indexed_events) if indexed_events is not None else
                     list(enumerate(self.data.get("events",[]))))
            for event_index,event in indexed:
                impression=event.get("impression")
                if impression:
                    groups.setdefault(str(impression),[]).append((event_index,event))
            ratio=int(self.config["pair_negative_ratio"] if negative_ratio is None else negative_ratio)
            cases=[]; group_count=max(1,len(groups))
            for group_index,(impression,events) in enumerate(groups.items()):
                positives=[item for item in events if item[1].get("action") in POSITIVE]
                negatives=[item for item in events if item[1].get("action") not in POSITIVE]
                if not positives or not negatives: continue
                impression_cases=[]
                for positive_index,(positive_source,positive) in enumerate(positives):
                    selected=negatives
                    if ratio>0 and len(selected)>ratio:
                        stable=f'{self.config["random_seed"]}:{impression}:{positive_index}'.encode()
                        local=random.Random(int.from_bytes(hashlib.sha256(stable).digest()[:8],"big"))
                        selected=local.sample(selected,ratio)
                    for negative_source,negative in selected:
                        # Emit both orientations. This makes the pair target exactly
                        # balanced, prevents a random left/right artifact, and gives
                        # every learned predicate an explicit anti-symmetric view.
                        for left_source,left,right_source,right,left_wins in (
                            (positive_source,positive,negative_source,negative,True),
                            (negative_source,negative,positive_source,positive,False),
                        ):
                            left_article=self.article(left["article"])
                            right_article=self.article(right["article"])
                            attrs=self._pair_features(
                                self.event_features(left),self.event_features(right),
                                left_article,right_article
                            )
                            impression_cases.append({
                                "case_id":self._pair_mining_case_id(
                                    impression,left_source,right_source
                                ),
                                "impression":impression,"attrs":attrs,
                                "positive":left_wins,
                                "temporal_fold":min(2,3*group_index//group_count),
                            })
                search_weight=1.0/len(impression_cases)
                for case in impression_cases:
                    case["search_weight"]=search_weight
                cases.extend(impression_cases)
            return cases

        @staticmethod
        def _pair_evidence_lineage(premises):
            """Canonical raw-evidence lineage for proof dependency grouping."""
            def canonical(predicate):
                seen=set()
                while predicate in PAIR_EVIDENCE_ALIASES and predicate not in seen:
                    seen.add(predicate)
                    predicate=PAIR_EVIDENCE_ALIASES[predicate]
                return predicate
            features={canonical(predicate) for predicate,_value in premises}
            return frozenset(
                "topic_interest" if feature in PAIR_REDUNDANT_INTEREST else feature
                for feature in features
            )

        @classmethod
        def _pair_dependency_lineage(cls,premises):
            """Directional evidence that may connect two proof dependencies.

            Orientation-invariant predicates can condition a useful rule, but they
            cannot identify which candidate should win. Excluding those gates here
            prevents unrelated text and taxonomy rules from becoming one dependency
            merely because both apply to the same history scope. The complete
            evidence lineage remains available to the miner above.
            """
            return cls._pair_evidence_lineage(premises).difference(
                CONDITIONAL_LLM_CONTEXT_PREDICATES
            )

        @classmethod
        def _pair_rules_share_dependency(cls,left_rule,right_rule):
            """Whether two selected rules must share one PeTTa proof dependency."""
            left_lineage=cls._pair_dependency_lineage(left_rule["premises"])
            right_lineage=cls._pair_dependency_lineage(right_rule["premises"])
            left_owner=left_rule.get("dependency_owner")
            right_owner=right_rule.get("dependency_owner")
            # An explicit owner is authoritative even when a conditional variant's
            # other premises have a distinct lineage.
            if ((left_owner and left_owner in right_lineage)
                    or (right_owner and right_owner in left_lineage)
                    or (left_owner and right_owner and left_owner==right_owner)):
                return True
            # Gate-only rules have no directional evidence and must not all collapse
            # into one dependency through empty-lineage equality.
            if not left_lineage or not right_lineage:
                return False
            if left_lineage==right_lineage:
                return True
            if not left_lineage.intersection(right_lineage):
                return False
            smaller=min(len(left_rule["coverage"]),len(right_rule["coverage"]))
            overlap=(len(left_rule["coverage"]&right_rule["coverage"])/smaller
                     if smaller else 1.0)
            return overlap>=0.9

        def _mine_pairwise(self,indexed_events=None,retention=None):
            """Mine the champion conditional pair rules and compile PeTTa proofs.

            Real fpMiner unary semantic rules seed conditional expansion with
            history scope. The seed itself is then removed so correlated text
            evidence cannot vote twice. Final CTVs use equal impression mass.
            """
            if retention is None:
                retention=self._retained_mining_population()
            if indexed_events is None:
                indexed_events=retention.records
            indexed_events=tuple(indexed_events)
            retention_audit=retention.audit.as_dict()
            started=time.perf_counter(); self._fit_pair_numeric_encoders(indexed_events)
            self._pair_categorical_labels={}
            discovery_cases=self._pair_training_cases(indexed_events=indexed_events)
            if not discovery_cases:
                self._active_pair_rule_ids=set(); self.pair_rules=[]
                self._pair_rule_sources=[]
                self.last_pair_mining={
                    "rules":0,"cases":0,
                    "reason":"no closed positive/negative impressions",
                    "retention":retention_audit,
                    "workspace_mode":MINING_WORKSPACE_MODE,
                    "workspace_sync":[],
                    "full_structure_research":False,
                }
                return self.last_pair_mining
            # Negative sampling is only a search-time optimisation for fpMiner.
            # Recalibrate every discovered structure over every within-impression
            # click-vs-skip pair, otherwise the sampled opponents make CTVs and
            # temporal-stability decisions depend on an arbitrary mining budget.
            population_cases=(discovery_cases if int(self.config["pair_negative_ratio"])==0
                              else self._pair_training_cases(
                                  negative_ratio=0,indexed_events=indexed_events
                              ))
            discovery_search_weight=math.fsum(
                case["search_weight"] for case in discovery_cases
            )
            # The two miners consume different support units. fpMiner counts raw
            # oriented rows in its MeTTa scratch space; target-aware search consumes
            # case weights whose total is one per usable impression. Never pass a
            # weighted threshold off as though fpMiner itself understood weights.
            fpminer_min_support=max(
                int(self.config["pair_min_support"]),
                math.ceil(len(discovery_cases)*0.001),
            )
            target_min_support=max(
                int(self.config["pair_min_support"]),
                math.ceil(discovery_search_weight*0.001),
            )
            vocabulary_min_support=target_min_support
            calibration_min_support=max(
                int(self.config["pair_min_support"]),math.ceil(len(population_cases)*0.001)
            )
            value_counts={feature:Counter() for feature in PAIR_FEATURES}
            for case in discovery_cases:
                for feature in PAIR_FEATURES:
                    if feature in case["attrs"]:
                        value_counts[feature][case["attrs"][feature]] += (
                            case["search_weight"]
                        )
            max_values=max(2,int(self.config["max_feature_values"])); vocabulary={}
            for feature,counts in value_counts.items():
                if feature in PAIR_CATEGORICAL_SIDE_PREDICATES:
                    continue
                ranked=[value for value,count in counts.most_common()
                        if value is not None and count>=vocabulary_min_support]
                if not ranked: continue
                keep=set(ranked[:max_values])
                if any(value not in keep for value in counts): keep.add("other")
                vocabulary[feature]=keep
            # Left/right categorical roles use one pooled, training-only
            # vocabulary. Mirrored cases therefore cannot keep one orientation
            # while mapping its reverse to a different symbol.
            for _family,(left_predicate,right_predicate) in (
                    PAIR_CATEGORICAL_SIDE_FAMILIES.items()):
                if (left_predicate not in value_counts
                        or right_predicate not in value_counts):
                    continue
                pooled=value_counts[left_predicate]+value_counts[right_predicate]
                ranked=[
                    value for value,count in pooled.most_common()
                    if value is not None and count>=2*vocabulary_min_support
                ]
                if not ranked: continue
                keep=set(ranked[:max_values])
                vocabulary[left_predicate]=set(keep)
                vocabulary[right_predicate]=set(keep)
            self._pair_feature_vocabulary=vocabulary
            bounded_discovery=[{**case,"attrs":self._bounded_pair_features(case["attrs"])}
                               for case in discovery_cases]
            bounded_population=[{**case,"attrs":self._bounded_pair_features(case["attrs"])}
                                for case in population_cases]
            workspace_sync=[]; workspace_plans=set()
            def sync_space(selected_features,depth,cases,case_policy):
                workspace_cases={}
                for case in cases:
                    case_id=case["case_id"]
                    facts=[]
                    for predicate in selected_features:
                        if predicate in case["attrs"]:
                            value=case["attrs"][predicate]
                            if (predicate in LLM_PAIR_PREDICATES
                                    and str(value).lower() in {
                                        "unknown","incomparable",
                                        "left_known","right_known",
                                    }):
                                # Annotation availability is not a preference and
                                # cannot become a real-fpMiner discovery seed.
                                continue
                            facts.append(
                                f'({predicate} {case_id} '
                                f'{self._metta_string(case["attrs"][predicate])})'
                            )
                    outcome="click" if case["positive"] else "skip"
                    facts.append(f'(engagement {case_id} {json.dumps(outcome)})')
                    if case_id in workspace_cases:
                        raise RuntimeError(f"duplicate stable pair case ID: {case_id}")
                    workspace_cases[case_id]=tuple(facts)
                plan_key=self._mining_workspace_plan(
                    "pair",selected_features,depth,case_policy
                )
                synced=self._mining_workspaces.sync(plan_key,workspace_cases)
                workspace_plans.add(plan_key); workspace_sync.append(synced.as_dict())
                return synced,plan_key,workspace_cases

            active=[feature for feature in PAIR_FEATURE_PROFILES[
                self.config["pair_feature_profile"]
            ] if feature in vocabulary]
            # The real MeTTa miner always owns unary discovery.  Only the legacy
            # strategy enumerates the curated deeper feature combinations.
            unary_active=tuple(
                feature for feature in active
                if feature not in PAIR_CATEGORICAL_SIDE_PREDICATES
            )
            plan=[(unary_active,2,bounded_discovery,"sampled_discovery")]
            if not unary_active: plan=[]
            scoped_categorical_plans=[]
            if (int(self.config["pair_conjunctions"])>=3
                    and "pair_history_scope" in active):
                scoped_categorical_plans=[
                    (predicate,"pair_history_scope")
                    for predicate in sorted(PAIR_CATEGORICAL_SIDE_PREDICATES)
                    if predicate in active
                ]
                # Accuracy-first categorical discovery sees the exhaustive closed
                # pair population. Opponent sampling may accelerate unrelated
                # semantic discovery, but it must not erase a global cold-start
                # category before impression-macro validation can examine it.
                plan.extend((features,3,bounded_population,"full_population")
                            for features in scoped_categorical_plans)
            raw=[]; fpminer_incremental=[]
            for selected_features,depth,cases,case_policy in plan:
                synced,plan_key,workspace_cases=sync_space(
                    selected_features,depth,cases,case_policy
                )
                mined=self._mine_incremental_workspace(
                    synced,plan=plan_key,cases=workspace_cases,
                    features=selected_features,depth=depth,
                    min_support=fpminer_min_support,
                    retention_units=retention.unit_ids,
                    retention_audit=retention_audit,workspace_kind="pair",
                )
                raw.extend(mined.output)
                fpminer_incremental.append(mined.audit.as_dict())
            rules=parse_rules([str(value) for value in raw],features=PAIR_FEATURES)
            categorical_emitted=sum(
                any(predicate in PAIR_CATEGORICAL_SIDE_PREDICATES
                    for predicate,_value in rule["premises"])
                for rule in rules
            )
            filtered_rules=[]; categorical_eligible=[]
            for rule in rules:
                side_premises=[
                    (predicate,value) for predicate,value in rule["premises"]
                    if predicate in PAIR_CATEGORICAL_SIDE_PREDICATES
                ]
                if not side_premises:
                    filtered_rules.append(rule); continue
                scopes=[value for predicate,value in rule["premises"]
                        if predicate=="pair_history_scope"]
                # Categorical priors are allowed only as actual fpMiner-emitted,
                # scope-conditioned rules. Side unaries and cross-family joins
                # are discovery artifacts, not serving rules.
                if (len(rule["premises"])!=2 or len(side_premises)!=1
                        or len(scopes)!=1
                        or str(scopes[0]).lower() in {"unknown","incomparable"}):
                    continue
                predicate,_value=side_premises[0]
                family=next(
                    name for name,predicates in PAIR_CATEGORICAL_SIDE_FAMILIES.items()
                    if predicate in predicates
                )
                rule.update(
                    categorical_fact_family=family,
                    scoped_categorical_prior=True,
                    evidence_relationship="dependent_variant_not_independent_vote",
                    dependency_owner=(
                        "pair_text_semantic_top3_mean"
                        if family=="llm_format" else
                        "pair_subcategory_affinity"
                        if family=="subcategory" else "topic_interest"
                    ),
                )
                categorical_eligible.append(rule)
                filtered_rules.append(rule)
            rules=filtered_rules
            categorical_search={
                "actual_miner":"recommendation/miner/fpMiner.metta",
                "plans":[list(plan) for plan in scoped_categorical_plans],
                "plan_population":"full exhaustive closed pair population",
                "miner_depth":3,
                "emitted_with_side_predicate":categorical_emitted,
                "eligible_scoped_rules":len(categorical_eligible),
                "eligible_scoped_rule_records":[{
                    "premises":[list(item) for item in rule["premises"]],
                    "source":rule["source"],
                    "discovery_ctv":rule.get("discovery_ctv"),
                    "support":rule.get("support"),
                } for rule in categorical_eligible],
                "rejected_side_rules":categorical_emitted-len(categorical_eligible),
                "scope_policy":"all known causal history-size buckets",
                "vocabulary":"shared train-only left/right; serving OOV abstains",
                "host_generated_rules":0,
            }
            target_search=None
            semantic=tuple(feature for feature in active
                           if feature in LLM_PAIR_PREDICATES)
            context=tuple(feature for feature in active
                          if feature in CONDITIONAL_LLM_CONTEXT_PREDICATES)
            semantic_seeds=[
                FpMinerUnary(
                    rule_id=rule["id"],predicate=rule["premises"][0][0],
                    value=rule["premises"][0][1],target=rule["target"],
                    source=rule["source"],
                )
                for rule in rules
                if len(rule["premises"])==1
                and rule["premises"][0][0] in semantic
            ]
            if semantic and context and semantic_seeds:
                # Search the complete population with equal impression mass.
                # fpMiner's real unary rules are mandatory provenance seeds;
                # conditional children must improve them in stable time folds.
                predicate_lineages={
                    feature:"+".join(sorted(
                        self._pair_evidence_lineage(((feature,"value"),))
                    ))
                    for feature in (*semantic,*context)
                }
                conditional_features=tuple(sorted(set((*semantic,*context))))
                conditional_cases={}
                for case in bounded_population:
                    values=[]
                    for feature in conditional_features:
                        value=case["attrs"].get(feature)
                        if (value is None or str(value).lower() in {
                                "unknown","incomparable",
                                "left_known","right_known"}):
                            values.append("ConditionalMissing")
                        else:
                            values.append(self._metta_string(value))
                    outcome="click" if case["positive"] else "skip"
                    conditional_cases[case["case_id"]]=(f'(conditional-case '
                        f'{case["case_id"]} '
                        f'{json.dumps(case["temporal_fold"])} '
                        f'{json.dumps(outcome)} '
                        f'{float(case["search_weight"]):.17g} '
                        f'{" ".join(values)})',)
                conditional_plan=self._mining_workspace_plan(
                    "pair_conditional",conditional_features,2,
                    "full_population_equal_impression",
                )
                conditional_workspace=self._mining_workspaces.sync(
                    conditional_plan,conditional_cases
                )
                workspace_plans.add(conditional_plan)
                workspace_sync.append(conditional_workspace.as_dict())
                conditional_result=mine_petta_conditional_patterns(
                    self.petta,conditional_workspace.space,
                    row_count=len(bounded_population),
                    fpminer_unaries=semantic_seeds,positive_target="click",
                    feature_order=conditional_features,
                    context_predicates=context,
                    predicate_lineages=predicate_lineages,
                    folds=(case["temporal_fold"] for case in bounded_population),
                    config=ConditionalMiningConfig(
                        min_support=target_min_support,
                        fold_min_support=max(1.0,target_min_support/3.0),
                        max_depth=2,
                        top_k=max(256,int(self.config["pair_max_rules"])*24),
                        min_usable_folds=2,
                        min_effect=float(self.config["pair_min_effect"]),
                        min_incremental_effect=0.0,
                        max_values_per_predicate=max_values,
                    ),
                )
                existing={(rule["premises"],rule["target"]) for rule in rules}
                for pattern in conditional_result.patterns:
                    premises=tuple(
                        (atom.predicate,atom.value) for atom in pattern.premises
                    )
                    key=(premises,"click")
                    if key in existing:
                        continue
                    rules.append({
                        "premises":premises,"target":"click",
                        "support":pattern.counts.tp,
                        "strength":pattern.precision,"confidence":0.0,
                        "conditional_incremental_effect":
                            pattern.incremental_effect,
                        "conditional_stable_incremental_effect":
                            pattern.stable_incremental_effect,
                        "conditional_incremental_wracc":
                            pattern.incremental_wracc,
                        "conditional_robust_incremental_wracc":
                            pattern.robust_incremental_wracc,
                        "conditional_evidence_lineages":
                            pattern.evidence_lineages,
                        "conditional_lineage_signature":
                            pattern.lineage_signature,
                        "conditional_variant_signature":
                            pattern.variant_signature,
                        "conditional_fpminer_seed_rule_ids":
                            pattern.fpminer_seed_rule_ids,
                        "dependency_owner":"pair_text_semantic_top3_mean",
                        "target_weighted_support":pattern.weighted.support,
                        "target_weighted_contingency":
                            pattern.weighted.as_dict(),
                        "target_count_contingency":pattern.counts.as_dict(),
                        "target_fold_statistics":[
                            fold.as_dict()
                            for fold in pattern.fold_statistics
                        ],
                        "source":
                            "recommendation/miner/conditionalMiner.metta",
                    })
                    existing.add(key)
                target_search={
                    "kind":"petta_conditional_seed_only",
                    "requires_real_fpminer_seed":True,
                    "semantic_predicates":list(semantic),
                    "context_predicates":list(context),
                    "fpminer_semantic_seeds":len(semantic_seeds),
                    "config":dict(conditional_result.config.__dict__),
                    "audit":conditional_result.audit.as_dict(),
                    "candidate_patterns":len(conditional_result.patterns),
                    "deeper_candidate_patterns":len(
                        conditional_result.patterns
                    ),
                }
            else:
                target_search={
                    "kind":"petta_conditional_seed_only",
                    "requires_real_fpminer_seed":True,
                    "semantic_predicates":list(semantic),
                    "context_predicates":list(context),
                    "fpminer_semantic_seeds":len(semantic_seeds),
                    "candidate_patterns":0,
                    "deeper_candidate_patterns":0,
                    "reason":(
                        "no active semantic/context vocabulary or real "
                        "fpMiner semantic seed"
                    ),
                }
            # Unary semantic rules seed discovery but do not also vote.  Their
            # conditional children and non-LLM fpMiner rules form the model.
            semantic_seed_ids={seed.rule_id for seed in semantic_seeds}
            removed=[
                rule for rule in rules
                if rule.get("id") in semantic_seed_ids
                and len(rule.get("premises",()))==1
                and rule["premises"][0][0] in LLM_PAIR_PREDICATES
            ]
            removed_ids={id(rule) for rule in removed}
            rules=[rule for rule in rules if id(rule) not in removed_ids]
            target_search.update({
                "semantic_seed_policy":"discovery_only",
                "discovery_only_seed_rules":[{
                    "rule_id":rule["id"],
                    "premises":[list(item) for item in rule["premises"]],
                    "source":rule["source"],
                    "support":rule["support"],
                    "discovery_ctv":rule["discovery_ctv"],
                } for rule in removed],
                "discovery_only_seed_count":len(removed),
                "candidate_conditional_children":sum(
                    rule.get("source","").endswith(
                        "conditionalMiner.metta"
                    ) for rule in rules
                ),
                "backoff_policy":"non-LLM mined rules remain active",
            })
            n=len(bounded_population); wins=sum(case["positive"] for case in bounded_population)
            base_rate=wins/n if n else 0.5
            impression_macro=True
            calibrated=[]
            calibration_started=time.perf_counter()
            selection_context=[target_min_support, float(self.config["pair_min_effect"]),
                [(rule["premises"],rule.get("scoped_categorical_prior") is True) for rule in rules]]
            with PairCalibrationWorkspace(
                self.petta, bounded_population, rules,
                evidence_k=float(self.config["pair_rule_selection_k"]),
                previous=getattr(self,"_pair_calibration_cache",None),
                selection_context=selection_context,
            ) as pair_calibration:
                for rule in rules:
                    calibration, petta_calibration, fold_calibrations, matched_counts=pair_calibration.calibrate(
                        rule, float(self.config["pair_rule_selection_k"])
                    )
                    joint, matched_negative=matched_counts
                    antecedent_total=joint+matched_negative
                    raw_pair_strength=(joint/antecedent_total if antecedent_total else 0.0)
                    raw_selection_k=float(self.config["pair_rule_selection_k"])
                    selection_count_confidence=(
                        antecedent_total/(antecedent_total+raw_selection_k)
                        if antecedent_total else 0.0
                    )
                    count_confidence=(
                        antecedent_total/(antecedent_total+CTV_EVIDENCE_K_DEFAULT)
                        if antecedent_total else 0.0
                    )
                    strength=calibration.positive.strength
                    negative_strength=calibration.negative.strength
                    calibrated_base_rate=calibration.applicable_target_base_rate
                    selection_confidence=calibration.positive.confidence
                    confidence=petta_calibration.positive.confidence
                    negative_confidence=petta_calibration.negative.confidence
                    activation_coverage=calibration.activation.weighted_fraction
                    is_scoped_categorical=rule.get("scoped_categorical_prior") is True
                    effect=strength-calibrated_base_rate; specificity=len(rule["premises"])
                    fold_effects=[]
                    fold_supports=[]
                    fold_effective_impressions=[]
                    for fold_calibration in fold_calibrations:
                        if fold_calibration is None: continue
                        fold_support=fold_calibration.positive.weighted_support
                        fold_effective=fold_calibration.positive.effective_impressions
                        macro_fold_min=target_min_support/3.0
                        if fold_support<max(1.0,macro_fold_min):
                            continue
                        fold_base=fold_calibration.applicable_target_base_rate
                        fold_strength=fold_calibration.positive.strength
                        fold_effects.append(fold_strength-fold_base)
                        fold_supports.append(fold_support)
                        fold_effective_impressions.append(fold_effective)
                    required_folds=3 if is_scoped_categorical else 2
                    stable_effect=(min(fold_effects)
                                   if len(fold_effects)>=required_folds else -1.0)
                    uses_impression_support=True
                    calibrated_support=(
                        calibration.positive.weighted_support
                        if uses_impression_support and calibration is not None
                        else antecedent_total
                    )
                    required_support=target_min_support
                    mined_support=rule["support"]
                    ctv_calibration_audit=None
                    selection_calibration_audit=None
                    if calibration is not None and petta_calibration is not None:
                        selection_calibration_audit=calibration.as_dict()
                        selection_calibration_audit["confidence_role"]=(
                            "host_rule_selection_only_not_petta_stv"
                        )
                        ctv_calibration_audit=petta_calibration.as_dict()
                        # Some experimental modes preserve raw conditional strengths
                        # or a raw unmatched branch. Record the exact CTV compiled for
                        # PeTTa, not merely the population object it was derived from.
                        ctv_calibration_audit["positive"]["strength"]=strength
                        ctv_calibration_audit["positive"]["confidence"]=confidence
                        ctv_calibration_audit["negative"]["strength"]=negative_strength
                        ctv_calibration_audit["negative"]["confidence"]=negative_confidence
                        ctv_calibration_audit["confidence_role"]=(
                            "petta_stv_evidence_encoded_with_fixed_k800"
                        )
                    rule.update(
                        strength=strength,confidence=confidence,
                        selection_confidence=selection_confidence,
                        raw_pair_strength=raw_pair_strength,
                        count_confidence=count_confidence,
                        selection_count_confidence=selection_count_confidence,
                        activation_coverage=activation_coverage,support=joint,
                        mined_support=mined_support,
                        antecedent_support=antecedent_total,joint_support=joint,
                        negative_strength=negative_strength,negative_confidence=negative_confidence,
                        lift=(strength/calibrated_base_rate if calibrated_base_rate else 0.0),effect=effect,
                        ctv_calibration=ctv_calibration_audit,
                        selection_calibration=selection_calibration_audit,
                        petta_evidence_k=CTV_EVIDENCE_K_DEFAULT,
                        pair_rule_selection_k=float(
                            self.config["pair_rule_selection_k"]
                        ),
                        ctv_estimation_mode="impression_macro_kish",
                        confidence_basis=(
                            "petta_kish_effective_impressions_k800"
                        ),
                        selection_confidence_basis=(
                            "kish_effective_impressions_with_pair_rule_selection_k"
                            if calibration is not None else
                            "raw_pair_count_with_pair_rule_selection_k_times_activation_coverage"
                        ),
                        calibration_base_rate=calibrated_base_rate,
                        temporal_fold_effects=[round(value,8) for value in fold_effects],
                        temporal_fold_weighted_supports=[round(value,8)
                                                         for value in fold_supports],
                        temporal_fold_kish_effective_impressions=[round(value,8)
                                                                  for value in fold_effective_impressions],
                        required_temporal_folds=required_folds,
                        calibrated_support=calibrated_support,
                        ctv_support=calibrated_support,
                        calibrated_support_unit=(
                            "equal_impression_weighted_activation_mass"
                            if uses_impression_support else "raw_oriented_pair_case"
                        ),
                        ctv_support_unit=(
                            "equal_impression_weighted_activation_mass"
                            if uses_impression_support else "raw_oriented_pair_case"
                        ),
                        required_calibrated_support=required_support,
                        stable_effect=stable_effect,
                        # Balanced orientations make 2p-1 an anti-symmetric learned
                        # vote margin.  It is later counted only when PeTTaChainer
                        # proves this mined rule for the grounded pair.
                        vote_weight=max(0.0,2.0*strength-1.0),
                        specificity=specificity,
                        quality=max(0.0,stable_effect)*selection_confidence
                                *math.log1p(calibrated_support)
                                *(1+0.2*(specificity-1)),
                    )
                    if (calibrated_support>=required_support and effect>0
                            and stable_effect>=float(self.config["pair_min_effect"])):
                        rule["coverage"]=pair_calibration.coverage(rule)
                        if len(rule["coverage"])!=antecedent_total:
                            raise RuntimeError("Pair coverage does not match grouped support")
                        calibrated.append(rule)
                self._pair_calibration_cache=pair_calibration.snapshot()
                calibration_cache_hit=pair_calibration.cache_hit
            calibration_seconds=time.perf_counter()-calibration_started
            def selection_quality(rule):
                return rule["quality"]
            calibrated.sort(key=lambda rule:(-selection_quality(rule),
                                             -rule["specificity"],
                                             -rule["antecedent_support"],rule["premises"]))
            selected=[]
            rule_cap=int(self.config["pair_max_rules"])
            def retain_candidates(candidates,limit=None,*,within_family=False):
                retained=0
                for rule in candidates:
                    redundant=False
                    for previous in selected:
                        if (within_family
                                and (previous["specificity"]==1)
                                != (rule["specificity"]==1)):
                            continue
                        union_cases=rule["coverage"]|previous["coverage"]
                        intersection_cases=rule["coverage"]&previous["coverage"]
                        if (impression_macro
                                or rule.get("scoped_categorical_prior") is True
                                or previous.get("scoped_categorical_prior") is True):
                            # Categorical priors are calibrated per impression;
                            # redundancy must use the same sample unit. Otherwise
                            # one large slate can erase a distinct portable rule.
                            union=math.fsum(
                                bounded_population[index]["search_weight"]
                                for index in union_cases
                            )
                            intersection=math.fsum(
                                bounded_population[index]["search_weight"]
                                for index in intersection_cases
                            )
                        else:
                            union=len(union_cases)
                            intersection=len(intersection_cases)
                        overlap=(intersection/union if union else 1.0)
                        if overlap>=0.98 and abs(rule["strength"]-previous["strength"])<0.02:
                            redundant=True; break
                    if not redundant:
                        selected.append(rule); retained+=1
                    if len(selected)>=rule_cap or (limit is not None and retained>=limit):
                        return True
                return False
            # A shared cap must not let either half of the hybrid starve the
            # other. Reserve deterministic quotas for the real fpMiner unary
            # backoff and target-expanded structures, then backfill unused slots
            # by the common quality order. During the reserved pass, redundancy
            # is evaluated within each family so at least one deeper rule can be
            # exercised even when it closely specializes a unary rule.
            unary=[rule for rule in calibrated if rule["specificity"]==1]
            deeper=[rule for rule in calibrated if rule["specificity"]>1]
            if unary and deeper:
                if rule_cap>=2:
                    unary_quota=(rule_cap+1)//2
                    deeper_quota=rule_cap-unary_quota
                    retain_candidates(iter(unary),unary_quota,within_family=True)
                    retain_candidates(iter(deeper),deeper_quota,within_family=True)
                    if len(selected)<rule_cap:
                        retain_candidates(iter(calibrated))
                else:
                    # A one-rule artifact cannot contain both families; retain
                    # the auditable real-miner backoff instead of silently
                    # presenting one host-expanded rule as the whole hybrid.
                    retain_candidates(iter(unary))
            else:
                retain_candidates(iter(calibrated))

            # Preserve useful specific variants, but make strongly nested evidence
            # dependent in PeTTa instead of confidence-inflating it. The residual
            # challenger keeps each conjunction as a separate evidence hyperedge
            # and compiles only its log-odds increment beyond selected parents.
            parents=list(range(len(selected)))
            def find(index):
                while parents[index]!=index:
                    parents[index]=parents[parents[index]]; index=parents[index]
                return index
            def union(left,right):
                left_root,right_root=find(left),find(right)
                if left_root!=right_root: parents[right_root]=left_root
            roots={}
            variants=Counter()
            residual_audit=None
            for left in range(len(selected)):
                for right in range(left+1,len(selected)):
                    if self._pair_rules_share_dependency(
                            selected[left],selected[right]):
                        union(left,right)
            for rule_index,rule in enumerate(selected):
                root=find(rule_index)
                cluster_index=roots.setdefault(root,len(roots)+1)
                dependency_id=f"pair_mined_cluster_{cluster_index}"
                variants[dependency_id]+=1
                rule.update(
                    id=dependency_id,dependency_id=dependency_id,
                    variant_id=f"{dependency_id}_v{variants[dependency_id]}",
                )
            if target_search is not None:
                compiled_children=[
                    rule for rule in selected
                    if rule.get("source","").endswith(
                        "conditionalMiner.metta")
                ]
                target_search.update({
                    "compiled_conditional_children":len(compiled_children),
                    "compiled_conditional_premises":[
                        [list(item) for item in rule["premises"]]
                        for rule in compiled_children
                    ],
                })
            calibrated_categorical=[
                rule for rule in calibrated
                if rule.get("scoped_categorical_prior") is True
            ]
            selected_categorical=[
                rule for rule in selected
                if rule.get("scoped_categorical_prior") is True
            ]
            categorical_search.update({
                "calibration":"mandatory equal-impression CTV regardless of global pair_ctv_mode",
                "temporal_gate":"all three source-order folds",
                "support_gate":(
                    "equal-impression weighted activation mass >= target_min_support; "
                    "Kish effective impressions determine confidence only"
                ),
                "redundancy":"equal-impression weighted activation Jaccard",
                "calibrated_scoped_rules":len(calibrated_categorical),
                "selected_scoped_rules":len(selected_categorical),
                "selected_scoped_premises":[
                    [list(item) for item in rule["premises"]]
                    for rule in selected_categorical
                ],
                "dependency_policy":"dependent alternative inside existing evidence owner; never another vote",
                "category_symbol_labels":{
                    symbol:self._pair_categorical_labels[symbol]
                    for symbol in sorted({
                        value for rule in categorical_eligible
                        for predicate,value in rule["premises"]
                        if predicate in PAIR_CATEGORICAL_SIDE_PREDICATES
                    })
                    if symbol in self._pair_categorical_labels
                },
            })
            used_features={predicate for rule in selected for predicate,_value in rule["premises"]}
            for _family,(left_predicate,right_predicate) in (
                    PAIR_CATEGORICAL_SIDE_FAMILIES.items()):
                if {left_predicate,right_predicate}.intersection(used_features):
                    # A one-sided rule still needs both observed values to enforce
                    # whole-family OOV/missing abstention at serving time.
                    used_features.update((left_predicate,right_predicate))
            self._pair_feature_vocabulary={feature:values for feature,values in vocabulary.items()
                                           if feature in used_features}
            sources=[]
            # Correlated variants are alternatives, not independent observations
            # to revise into one conclusion.  Give each variant an isolated PeTTa
            # proof channel in proof-margin mode, while retaining its logical
            # dependency as a separate argument.  The scorer will still take at
            # most one inferred margin per dependency.
            isolate_variants=True
            for rule in selected:
                rule.setdefault("source","recommendation/miner/fpMiner.metta")
                terms=[f'({predicate.title()} $pair {self._metta_string(value)})'
                       for predicate,value in rule["premises"]]
                premise=terms[0] if len(terms)==1 else f"(And {' '.join(terms)})"
                proof_strength=rule.get("proof_strength",rule["strength"])
                proof_confidence=rule.get("proof_confidence",rule["confidence"])
                negative_strength=(0.5 if "proof_strength" in rule
                                   else rule["negative_strength"])
                negative_confidence=(0.0 if "proof_strength" in rule
                                     else rule["negative_confidence"])
                ctv=(f'(CTV (STV {proof_strength} {proof_confidence}) '
                     f'(STV {negative_strength} {negative_confidence}))')
                proof_channel=(rule["variant_id"] if isolate_variants
                               else rule["dependency_id"])
                rule["proof_channel_id"]=proof_channel
                dependency=json.dumps(rule["dependency_id"])
                channel=json.dumps(proof_channel)
                conclusion=(f'(MinedPairPreference $pair {dependency} {channel})'
                            if isolate_variants else
                            f'(MinedPairPreference $pair {dependency})')
                variant_source=(
                    f'(: {rule["variant_id"]} (Implication {premise} '
                    f'{conclusion}) {ctv})'
                )
                sources.append(variant_source)
                if isolate_variants:
                    # This compiler-issued contract is checked before applying the
                    # alpha-normalized proof optimization.  Hand-written or future
                    # nonlocal rules therefore fail closed instead of being
                    # silently treated as extensional channel templates.
                    rule["proof_factorization"]={
                        "schema":"isolated_extensional_pair_channel_v1",
                        "case_variable":"$pair",
                        "premise_tv":[1.0,1.0],
                        "single_channel_producer":True,
                        "dependency_id":rule["dependency_id"],
                        "proof_channel_id":proof_channel,
                        "premises":[list(item) for item in rule["premises"]],
                        "rule_source_sha256":hashlib.sha256(
                            variant_source.encode("utf-8")
                        ).hexdigest(),
                    }
                rule.pop("coverage",None)
            merge_ids=set()
            if selected:
                proof_roots=(
                    sorted({(rule["dependency_id"],rule["proof_channel_id"])
                            for rule in selected})
                    if isolate_variants else
                    [(dependency_id,dependency_id) for dependency_id in sorted(
                        {rule["dependency_id"] for rule in selected}
                    )]
                )
                for root_index,(dependency_id,proof_channel) in enumerate(proof_roots,1):
                    dependency=json.dumps(dependency_id)
                    channel=json.dumps(proof_channel)
                    pair_signal=(f'(PairSignal $pair {dependency} {channel})'
                                 if isolate_variants else
                                 f'(PairSignal $pair {dependency})')
                    mined_signal=(f'(MinedPairPreference $pair {dependency} {channel})'
                                  if isolate_variants else
                                  f'(MinedPairPreference $pair {dependency})')
                    merge_id=f"pair_merge_rule_{root_index}"
                    merge_ids.add(merge_id)
                    decision_id=f"pair_decision_rule_{root_index}"
                    merge_ids.add(decision_id)
                    sources.extend((
                        f'(: {decision_id} (Implication '
                        f'{mined_signal} {pair_signal}) '
                        '(CTV (STV 1.0 1.0) (STV 0.0 1.0)))',
                        # This is a one-way decision adapter, not a claim that
                        # every family is necessary for PairWin. Bayesian inversion
                        # would feed other families back through the shared target
                        # and invent evidence in an otherwise absent channel.
                        f'(: (no_inverse {merge_id}) (Implication {pair_signal} '
                        '(PairWin $pair)) (CTV (STV 1.0 1.0) (STV 0.0 1.0)))',
                    ))
            self._pair_rule_sources=sources
            self._active_pair_rule_ids={
                identifier for rule in selected
                for identifier in (rule["dependency_id"],rule["variant_id"])
            }
            if selected: self._active_pair_rule_ids.update(merge_ids)
            self.pair_rules=selected
            self.last_pair_mining={
                "rules":len(selected),"cases":len(discovery_cases),"source_cases":n,
                "wins":wins,"losses":n-wins,
                "pair_target_semantics":{
                    "training_unit":"one closed observed training impression",
                    "eligible_impression":(
                        "contains at least one observed clicked and one observed "
                        "nonclicked candidate"
                    ),
                    "pair_construction":(
                        "every observed clicked-versus-nonclicked candidate pair; "
                        "both left/right orientations"
                    ),
                    "positive_target":(
                        "left candidate is the observed clicked candidate and right "
                        "candidate is the observed nonclicked candidate"
                    ),
                    "interpretation":(
                        "conditional within-impression pair-ordering target; not a "
                        "universal item-relevance claim"
                    ),
                },
                "evidence_clusters":len(roots),
                "proof_channels":len(proof_roots) if selected else 0,
                "proof_channel_mode":(
                    "variant_isolated" if isolate_variants else "shared_dependency"
                ),
                "proof_factorization":{
                    "enabled":bool(selected and isolate_variants),
                    "mode":"alpha_normalized_isolated_channels",
                    "safety_contract":"isolated_extensional_pair_channel_v1",
                    "maximum_templates":len(proof_roots) if selected else 0,
                    "host_applicability":"exact categorical premise join",
                    "reasoner_role":"two-hop channel proof and inferred STV",
                },
                "base_rate":round(base_rate,8),
                "min_support":target_min_support,
                "min_support_unit":"equal_impression_mass_target_search_only",
                "fpminer_min_support":fpminer_min_support,
                "fpminer_support_unit":"raw_oriented_pair_case",
                "target_min_support":target_min_support,
                "target_support_unit":"equal_impression_mass",
                "calibration_min_support":calibration_min_support,
                "calibration_min_support_unit":"raw_oriented_pair_case",
                "selected_ctv_min_support":target_min_support,
                "selected_ctv_min_support_unit":
                    "equal_impression_weighted_activation_mass",
                "selected_ctv_support_policy":{
                    "ordinary_rules":
                        "equal_impression_weighted_activation_mass",
                    "scoped_categorical_rules":(
                        "equal_impression_weighted_activation_mass"
                    ),
                },
                "miner_calls":len(plan),
                "fpminer_query_calls":sum(
                    item["miner_calls"] for item in fpminer_incremental
                ),
                "fpminer_incremental":fpminer_incremental,
                "workspace_mode":MINING_WORKSPACE_MODE,
                "workspace_sync":workspace_sync,
                "workspace_plans":len(workspace_plans),
                "retention":retention_audit,
                "full_structure_research":any(
                    item.get("full_structure_research",False)
                    for item in fpminer_incremental
                ),
                # No held-out outcomes participate in this training-population
                # estimate.
                "full_population_ctv_estimation":True,
                "pair_calibration":{
                    "runtime":"PeTTa grouped impression-macro CTV",
                    "cache_hit":calibration_cache_hit,
                    "seconds":round(calibration_seconds,6),
                    "population_fingerprint":self._pair_calibration_cache["fingerprint"],
                },
                "discovery_sample":{
                    "purpose":"rule_structure_discovery_only",
                    "oriented_pair_cases":len(bounded_discovery),
                    "complete_impressions":len({
                        case["impression"] for case in bounded_discovery
                    }),
                    "negative_opponents_per_positive":int(
                        self.config["pair_negative_ratio"]
                    ),
                    "sampling_policy":(
                        "all negative opponents"
                        if int(self.config["pair_negative_ratio"])==0 else
                        "deterministic capped negative opponents per positive"
                    ),
                    "held_out_evaluation_labels_used":False,
                    "discovery_statistics_reused_for_final_ctv_estimation":False,
                },
                "ctv_estimation_population":{
                    "purpose":"CTV estimation, temporal gates and rule selection",
                    "oriented_pair_cases":len(bounded_population),
                    "complete_impressions":len({
                        case["impression"] for case in bounded_population
                    }),
                    "opponent_sampling":"none",
                    "source":(
                        "all clicked-versus-nonclicked oriented pairs from complete "
                        "retained closed training impressions"
                    ),
                    "held_out_evaluation_labels_used":False,
                    "ordinary_rule_weighting":
                        "one total mass per impression with Kish effective support",
                    "scoped_categorical_weighting":(
                        "one total mass per impression with Kish effective support"
                    ),
                },
                "miner_strategy":"petta_conditional_seed_only",
                "ctv_evidence_k":float(self.config["ctv_evidence_k"]),
                "pair_ctv_mode":self.config["pair_ctv_mode"],
                "petta_ctv_evidence_k":CTV_EVIDENCE_K_DEFAULT,
                "pair_rule_selection_k":float(
                    self.config["pair_rule_selection_k"]
                ),
                "pair_ctv_evidence_k":float(self.config["pair_ctv_evidence_k"]),
                "pair_ctv_evidence_k_status":(
                    "deprecated alias of pair_rule_selection_k; never used to "
                    "encode PeTTa STV confidence"
                ),
                "confidence_contract":(
                    "PeTTa STV confidence = evidence/(evidence+800); configurable "
                    "selection K affects host-side rule selection only"
                ),
                "pair_dependency_mode":"clustered",
                "residual_hypergraph":residual_audit,
                "target_search":target_search,
                "categorical_search":categorical_search,
                "search_weight_unit":"equal_impression_mass_target_search_only",
                "search_weight_total":round(discovery_search_weight,8),
                "feature_profile":self.config["pair_feature_profile"],
                "rules_by_premises":dict(sorted(Counter(rule["specificity"] for rule in selected).items())),
                "feature_vocabulary":{feature:len(values) for feature,values
                                      in self._pair_feature_vocabulary.items()},
                "numeric_evidence":{
                    source:encoder.to_metadata()
                    for source,encoder in self._numeric_pair_encoders.items()
                },
                "numeric_evidence_fitting":{
                    "split":"training_only",
                    "pair_population":"all_unordered_same_impression_candidates",
                    "target_labels_used":False,
                    "weight_unit":"equal_impression_mass_per_feature",
                    "delta_direction":"restored_only_after_magnitude_bin_transform",
                },
                "seconds":round(time.perf_counter()-started,3),
            }
            return self.last_pair_mining

        @staticmethod
        def _serving_model_digest(payload):
            encoded=json.dumps(
                payload,sort_keys=True,separators=(",",":"),ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
            return hashlib.sha256(encoded).hexdigest()

        def serving_model(self):
            """Return a content-addressed immutable model for scorer startup.

            The artifact contains learned symbolic vocabularies, calibrated rules,
            numeric encoders and the exact MeTTa compiler output. It intentionally
            excludes user/session state, proof caches and training events so every
            serving replica starts clean from one auditable model version.
            """
            payload={
                "schema":(SERVING_MODEL_SCHEMA_LEGACY if self._metta_string_encoding=="legacy_ascii"
                          else SERVING_MODEL_SCHEMA),
                "source_rule_version":int(self.version),
                "symbolic_only":bool(self.symbolic_only),
                "config":copy.deepcopy(self.config),
                "feature_vocabulary":{
                    predicate:sorted(values)
                    for predicate,values in self._feature_vocabulary.items()
                },
                "pair_feature_vocabulary":{
                    predicate:sorted(values)
                    for predicate,values in self._pair_feature_vocabulary.items()
                },
                "pair_categorical_labels":dict(
                    sorted(self._pair_categorical_labels.items())
                ),
                "numeric_pair_encoders":{
                    source:encoder.to_metadata()
                    for source,encoder in self._numeric_pair_encoders.items()
                },
                "point_rules":copy.deepcopy(self.mined_rules),
                "pair_rules":copy.deepcopy(self.pair_rules),
                "compiled_point_rules":list(self._point_rule_sources),
                "compiled_point_channels":list(self._point_channel_sources),
                "compiled_pair_rules":list(self._pair_rule_sources),
                "active_point_rule_ids":sorted(self._active_rule_ids),
                "active_pair_rule_ids":sorted(self._active_pair_rule_ids),
                "click_base_rate":float(self._click_base_rate),
                "tie_break_stats":copy.deepcopy(self._tie_break_stats),
            }
            if self._metta_string_encoding!="legacy_ascii":
                payload["metta_string_encoding"]=self._metta_string_encoding
                payload["declared_context_features"]=list(self._declared_context_features)
                payload["target_mapping"]=self._target_mapping
                payload["recommendation_schema_id"]=self._recommendation_schema_id
            return {
                **payload,
                "model_sha256":self._serving_model_digest(payload),
            }

        def _load_serving_model(self,model):
            """Validate and install a frozen model without rerunning fpMiner."""
            if not isinstance(model,dict) or model.get("schema") not in {SERVING_MODEL_SCHEMA_LEGACY,SERVING_MODEL_SCHEMA}:
                raise ValueError("unsupported serving model schema")
            expected_encoding=("legacy_ascii" if model["schema"]==SERVING_MODEL_SCHEMA_LEGACY else "unicode")
            actual_encoding=(model.get("metta_string_encoding",expected_encoding)
                             if model["schema"]==SERVING_MODEL_SCHEMA_LEGACY
                             else model.get("metta_string_encoding"))
            if (actual_encoding!=expected_encoding
                    or self._metta_string_encoding!=expected_encoding):
                raise ValueError("unsupported serving model string encoding")
            model_features=model.get("declared_context_features",[])
            if (not isinstance(model_features,list)
                    or model_features!=list(self._declared_context_features)):
                raise ValueError("serving model feature schema does not match the data")
            if model.get("target_mapping")!=self._target_mapping:
                raise ValueError("serving model target mapping does not match the data")
            if model.get("recommendation_schema_id")!=self._recommendation_schema_id:
                raise ValueError("serving model schema_id does not match the data")
            payload={key:value for key,value in model.items()
                     if key!="model_sha256"}
            expected=self._serving_model_digest(payload)
            if not hmac.compare_digest(
                    str(model.get("model_sha256","")),expected):
                raise ValueError("serving model digest does not match its content")
            if bool(model.get("symbolic_only"))!=self.symbolic_only:
                raise ValueError("serving model evidence mode does not match scorer")

            def vocabulary(field):
                raw=model.get(field)
                if not isinstance(raw,dict):
                    raise ValueError(f"serving model has no valid {field}")
                parsed={}
                for predicate,values in raw.items():
                    if (not isinstance(predicate,str)
                            or not isinstance(values,list)
                            or any(not isinstance(value,str) for value in values)):
                        raise ValueError(f"serving model has invalid {field}")
                    parsed[predicate]=set(values)
                return parsed

            point_rules=copy.deepcopy(model.get("point_rules"))
            pair_rules=copy.deepcopy(model.get("pair_rules"))
            if not isinstance(point_rules,list) or not isinstance(pair_rules,list):
                raise ValueError("serving model rules must be lists")
            for rule in (*point_rules,*pair_rules):
                if not isinstance(rule,dict) or not isinstance(
                        rule.get("premises"),list):
                    raise ValueError("serving model contains an invalid rule")
                rule["premises"]=[tuple(item) for item in rule["premises"]]
            if (model["schema"]==SERVING_MODEL_SCHEMA
                    and any(predicate not in self._point_feature_names()
                            for rule in point_rules for predicate,_value in rule["premises"])):
                raise ValueError("serving model point rules exceed its feature schema")
            source_fields=(
                "compiled_point_rules","compiled_point_channels",
                "compiled_pair_rules",
            )
            sources={field:model.get(field) for field in source_fields}
            if any(not isinstance(value,list)
                   or any(not isinstance(item,str) for item in value)
                   for value in sources.values()):
                raise ValueError("serving model compiled rules must be string lists")

            self._feature_vocabulary=vocabulary("feature_vocabulary")
            self._pair_feature_vocabulary=vocabulary("pair_feature_vocabulary")
            labels=model.get("pair_categorical_labels")
            if (not isinstance(labels,dict)
                    or any(not isinstance(key,str) or not isinstance(value,str)
                           for key,value in labels.items())):
                raise ValueError("serving model categorical labels are invalid")
            self._pair_categorical_labels=dict(labels)
            encoders=model.get("numeric_pair_encoders")
            if not isinstance(encoders,dict):
                raise ValueError("serving model numeric encoders are invalid")
            self._numeric_pair_encoders={
                source:QuantileNumericEvidence.from_metadata(metadata)
                for source,metadata in encoders.items()
            }
            self.mined_rules=point_rules
            self.mined_output=[]
            self.pair_rules=pair_rules
            self._point_rule_sources=list(sources["compiled_point_rules"])
            self._point_channel_sources=list(sources["compiled_point_channels"])
            self._pair_rule_sources=list(sources["compiled_pair_rules"])
            self._active_rule_ids=set(model.get("active_point_rule_ids") or ())
            self._active_pair_rule_ids=set(
                model.get("active_pair_rule_ids") or ()
            )
            self._click_base_rate=float(model.get("click_base_rate"))
            if not 0.0<=self._click_base_rate<=1.0:
                raise ValueError("serving model click base rate is invalid")
            tie_break_stats=model.get("tie_break_stats")
            if not isinstance(tie_break_stats,dict):
                raise ValueError("serving model tie-break statistics are invalid")
            self._tie_break_stats=copy.deepcopy(tie_break_stats)

            # Fail before accepting traffic if compiler metadata and rule objects
            # disagree. PeTTa then receives exactly the validated source snapshot.
            self._point_channel_topology()
            self._compile_pair_rule_matcher()
            self.engine.replace([
                *self._point_rule_sources,*self._point_channel_sources,
                *self._pair_rule_sources,*LIVE_NEGATIVE_RULE_SOURCES,
            ])
            self.version=max(1,int(model.get("source_rule_version",1)))
            self.pending_events=0
            self._last_mined_event_sequence=self._event_sequence
            self.last_mined_at=time.time()
            self.last_pair_mining={
                "execution":"serving_model_load",
                "rules":len(self.pair_rules),
                "model_sha256":expected,
            }
            self.last_mining={
                "execution":"serving_model_load",
                "rules":len(self.mined_rules),
                "pair_rules":len(self.pair_rules),
                "model_sha256":expected,
                "version":self.version,
            }
            self._prewarm_serving_channels()
            self._startup_mode="serving_model"
            self._serving_model_sha256=expected

        def _prewarm_serving_channels(self):
            """Resolve model-invariant proof templates before readiness.

            Isolated point/pair channel proofs depend on their compiled rule and
            certain premise facts, not on a user's case identifier. Loading one
            alpha-normalized template per rule removes the first request's query
            penalty. Case-level caches are then cleared so no synthetic warm-up
            identity can be served as user evidence.
            """
            started=time.perf_counter()
            content_cache=self._prewarm_candidate_content_cache()
            point_specs=[]
            for index,rule in enumerate(self.mined_rules):
                attrs=dict(rule["premises"])
                point_specs.append((
                    f"warm_point_article_{index}",f"warm_point_case_{index}",
                    attrs,attrs,
                ))
            if point_specs:
                # Shared-target modes consume grounded candidate atoms. Weighted
                # mode is factorized and intentionally skips this mutation.
                if self.config.get("aggregation")!="weighted":
                    self._ensure_candidate_specs(point_specs)
                self._proofs_for_specs(point_specs)

            pair_specs=[]
            if (self.config.get("ranking_mode")=="pairwise"
                    and self.pair_rules):
                pair_specs=[
                    (f"warm_pair_case_{index}",dict(rule["premises"]))
                    for index,rule in enumerate(self.pair_rules)
                ]
                self._ensure_pair_specs(pair_specs)
                self._proofs_for_pair_specs(pair_specs)

            audit={
                "status":"complete",
                "seconds":round(time.perf_counter()-started,6),
                "point_channels":len(self._point_channel_proof_cache),
                "pair_channels":len(self._pair_channel_proof_cache),
                "point_reasoner_query_calls":self._point_query_calls,
                "pair_reasoner_query_calls":self._pair_query_calls,
                "content_cache":content_cache,
            }
            self._proof_cache.clear()
            self._pair_proof_cache.clear()
            self._pair_case_attrs.clear()
            self._pair_margin_cache.clear()
            self._point_query_calls=0
            self._point_query_roots=0
            self._point_pruned_query_roots=0
            self._point_channel_activations=0
            self._point_reused_channel_activations=0
            self._pair_query_calls=0
            self._pair_query_roots=0
            self._pair_pruned_query_roots=0
            self._pair_channel_activations=0
            self._pair_reused_channel_activations=0
            self._startup_prewarm=audit
            return audit

        def _rebuild_tie_break_stats(self,indexed_events=None):
            """Build safe, training-only priors used only for exact proof ties.

            The symbolic score remains the decision signal.  MIND's bounded
            predicates intentionally collapse many articles to the same proof, so
            a small empirical editorial prior makes the order of an exact tie
            useful without allowing metadata to override a proof with a different
            score.  Beta(1, 9) smoothing matches the dataset CTR bucket prior.
            """
            totals={"topic":Counter(),"format":Counter(),"subcategory":Counter()}
            positives={"topic":Counter(),"format":Counter(),"subcategory":Counter()}
            indexed=(list(indexed_events) if indexed_events is not None else
                     list(enumerate(self.data.get("events",[]))))
            for _event_index,event in indexed:
                try:
                    article=self.article(event["article"])
                except (KeyError,ValueError):
                    continue
                for key in totals:
                    value=str(article.get(key,"unknown"))
                    totals[key][value]+=1
                    positives[key][value]+=event.get("action") in POSITIVE
            self._tie_break_stats={
                key:{value:(positives[key][value]+1)/(count+10.0)
                     for value,count in totals[key].items() if count}
                for key in totals
            }

        def _tie_break(self, article):
            return {
                "topic_prior":self._tie_break_stats.get("topic",{}).get(
                    str(article.get("topic",article.get("category","unknown"))),0.0),
                "format_prior":self._tie_break_stats.get("format",{}).get(
                    str(article.get("format","unknown")),0.0),
                "subcategory_prior":self._tie_break_stats.get("subcategory",{}).get(
                    str(article.get("subcategory","unknown")),0.0),
            }

        @staticmethod
        def _proof_ranking_signature(row):
            """Ranking evidence derived exclusively from PeTTa-backed signals."""
            stv=row.get("stv",{})
            return (
                float(row.get("ranking_score",row.get("score",0.0))),
                float(row.get("pairwise_score",0.0) or 0.0),
                float(row.get("score",0.0)),
                float(stv.get("strength",0.0)),
                float(stv.get("confidence",0.0)),
            )

        @staticmethod
        def _ranking_signature(row):
            """Comparable signal used by serving and replay AUC.

            The first three components are proof-derived. The final three are
            consulted only when those proof values are equal, matching the sort
            order in :meth:`_rank` without turning a calibrated score into noisy
            pseudo-precision.
            """
            tie=row.get("tie_break",{})
            stv=row.get("stv",{})
            return (*ModelLifecycleMixin._proof_ranking_signature(row),
                float(tie.get("topic_prior",0.0)),
                float(tie.get("format_prior",0.0)),
                float(tie.get("subcategory_prior",0.0)),
            )

        @staticmethod
        def _pointwise_signature(row):
            tie=row.get("tie_break",{}); stv=row.get("stv",{})
            return (float(row.get("score",0.0)),float(stv.get("strength",0.0)),
                    float(stv.get("confidence",0.0)),float(tie.get("topic_prior",0.0)),
                    float(tie.get("format_prior",0.0)),
                    float(tie.get("subcategory_prior",0.0)))

        def _capture_background_mining(self):
            """Capture one causal training snapshot without copying static corpora."""
            with self.lock:
                if self._closed:
                    raise RuntimeError("recommendation Lab is closed")
                retained_relational_proofs=self._retained_live_relational_proofs()
                snapshot_data=dict(self.data)
                # These are the only source structures mutated by live feedback.
                # Articles, vectors, adapters and frozen workspaces are immutable and
                # intentionally shared to keep the short capture phase bounded.
                snapshot_data["events"]=copy.deepcopy(self.data.get("events",[]))
                snapshot_data["users"]=copy.deepcopy(self.data.get("users",{}))
                snapshot_config=self.config.copy()
                sequence=self._event_sequence; base_version=self.version

                staged=copy.copy(self)
                staged.instance_id=f"{self.instance_id}-staged-{sequence}"
                staged.lock=threading.RLock()
                staged.data=snapshot_data
                staged.config=snapshot_config
                staged.engine=IsolatedPeTTaChainer()
                # The long-lived PeTTa runtime (and, when enabled, its persistent
                # workspace cache) remains shared. MINER_LOCK serializes every use.
                staged.petta=self.petta
                staged._closed=False; staged._background_mining=None
                staged._staged_background_build=True
                staged._event_sequence=sequence
                staged._last_mined_event_sequence=self._last_mined_event_sequence
                staged.pending_events=0
                staged.runs=[]; staged.feed_cache=OrderedDict()
                staged._feed_rank_cache_hits=0; staged._feed_rank_cache_misses=0
                staged._feed_sessions={}
                staged._online_events=[]
                staged._popularity=Counter(
                    event["article"] for event in snapshot_data["events"]
                    if event.get("action") in POSITIVE
                )
                staged._tie_break_stats={}
                staged._loaded_candidates=set(); staged._proof_cache={}
                staged._loaded_point_channels=set()
                staged._point_channel_proof_cache={}
                staged._point_channel_templates={}
                staged._point_query_calls=0; staged._point_query_roots=0
                staged._point_pruned_query_roots=0
                staged._point_channel_activations=0
                staged._point_reused_channel_activations=0
                staged._last_point_completeness={}
                staged._last_point_cache_stats={}
                staged._loaded_pairs=set(); staged._pair_proof_cache={}
                staged._loaded_pair_channels=set()
                staged._pair_channel_proof_cache={}
                staged._pair_channel_templates={}; staged._pair_proof_origins={}
                staged._pair_case_attrs={}; staged._pair_margin_cache={}
                staged._pair_query_calls=0; staged._pair_query_roots=0
                staged._pair_pruned_query_roots=0
                staged._pair_channel_activations=0
                staged._pair_reused_channel_activations=0
                staged._relational_feature_cache={}
                staged._loaded_relational_statements=set()
                # Event proof references are immutable training provenance. Keep
                # their records in the staged snapshot even though derived-feature
                # and worker caches always start cold.
                staged._live_relational_proof_ledger=retained_relational_proofs
                staged._candidate_relational_proof_refs={}
                staged._relational_query_calls=0
                staged._relational_query_roots=0
                return MiningSnapshot(sequence,base_version,staged)

        def _build_background_mining(self,snapshot):
            """Fully rebuild rules on a staged object while the old scorer serves."""
            staged=snapshot.payload
            try:
                staged.mine()
                return staged
            except BaseException:
                staged.engine.close()
                staged.engine=None
                raise

        @staticmethod
        def _dispose_background_mining(staged):
            engine=getattr(staged,"engine",None)
            if engine is not None:
                engine.close()
                staged.engine=None

        @_deferred_interrupts()
        def _promote_background_mining(self,snapshot,staged):
            """Adopt one coherent staged rule/worker snapshot if it is still current."""
            previous_engine=adopted_engine=None
            try:
                with self.lock:
                    if (self._closed or self.version!=snapshot.base_version
                            or self.config!=staged.config):
                        return {"promoted":False,"reason":"stale_source"}
                    if staged.engine is None or staged.engine.pid is None:
                        raise RuntimeError("staged PeTTaChainer worker is not ready")
                    expected_version=snapshot.base_version+1
                    if staged.version!=expected_version:
                        raise RuntimeError("staged mining version is inconsistent")
                    # The build may overlap newly served cards or accepted feedback.
                    # Preserve only proof records that remain reachable from the
                    # current event/served-context ledgers before retiring old caches.
                    retained_relational_proofs=self._retained_live_relational_proofs(
                        getattr(staged,"_live_relational_proof_ledger",{})
                    )
                    mining_report={
                        **(staged.last_mining or {}),
                        "version":expected_version,
                        "execution":"background",
                        "build_mode":BACKGROUND_MINING_BUILD_MODE,
                        "event_sequence":snapshot.event_sequence,
                        "workspace_prune":{"removed":[],"error":None,"deferred":True},
                    }

                    # Prepare the whole new serving state without touching the
                    # live one, so that it can be installed in a single step.
                    published={
                        field:getattr(staged,field)
                        for field in BACKGROUND_MODEL_FIELDS
                    }
                    # Absent until a mine has found pair cases.
                    if hasattr(staged,"_pair_calibration_cache"):
                        published["_pair_calibration_cache"]=staged._pair_calibration_cache
                    published.update(
                        engine=staged.engine,
                        version=expected_version,
                        _last_mined_event_sequence=snapshot.event_sequence,
                        pending_events=max(
                            0,self._event_sequence-snapshot.event_sequence
                        ),
                        last_mined_at=time.time(),
                        last_mining=mining_report,
                        # Proof-channel templates depend only on the promoted rules
                        # and describe facts already loaded in the adopted worker.
                        _loaded_point_channels=staged._loaded_point_channels,
                        _point_channel_proof_cache=staged._point_channel_proof_cache,
                        _point_channel_templates=staged._point_channel_templates,
                        _loaded_pair_channels=staged._loaded_pair_channels,
                        _pair_channel_proof_cache=staged._pair_channel_proof_cache,
                        _pair_channel_templates=staged._pair_channel_templates,
                        _loaded_candidates=set(), _loaded_pairs=set(),
                        _point_query_calls=0, _point_query_roots=0,
                        _point_pruned_query_roots=0,
                        _point_channel_activations=0,
                        _point_reused_channel_activations=0,
                        _last_point_completeness={},
                        _last_point_cache_stats={},
                        _proof_cache={}, _pair_proof_cache={},
                        _pair_case_attrs={},
                        _pair_margin_cache={}, _pair_proof_origins={},
                        _relational_feature_cache={},
                        _loaded_relational_statements=set(),
                        _live_relational_proof_ledger=retained_relational_proofs,
                        _candidate_relational_proof_refs={},
                        _relational_query_calls=0,
                        _relational_query_roots=0,
                        # The served-impression ledger is deliberately preserved,
                        # so feedback on a card rendered just before promotion
                        # remains valid. Only the page cache is reset.
                        feed_cache=type(self.feed_cache)(),
                    )
                    previous_engine,adopted_engine=self.engine,staged.engine
                    # Keep the old values alive so that no finalizer can run
                    # partway through the update.
                    replaced=dict(self.__dict__)
                    # One C-level call: an interrupt lands before or after it,
                    # never between two fields.
                    self.__dict__.update(published)

                    # Pruning can block, and so can be interrupted. The new state
                    # is already fully published by this point.
                    mining_report["workspace_prune"]={
                        **self._prune_mining_workspace_cache(),"deferred":False,
                    }
                    outcome={
                        "promoted":True,"version":self.version,
                        "event_sequence":snapshot.event_sequence,
                        "pending_events":self.pending_events,
                    }
            finally:
                # If the new state was installed, the Lab owns the new worker
                # and the old one is retired. Holders of the lock are done with it.
                if adopted_engine is not None and self.engine is adopted_engine:
                    staged.engine=None
                    try:
                        previous_engine.close()
                    except BaseException:
                        pass
            return outcome

        def _background_remine_due(self):
            with self.lock:
                return (not self._closed
                        and self.pending_events>=int(self.config["mine_interval"]))

        def close(self):
            """Cancel future promotions and release the active proof worker."""
            with self.lock:
                self._closed=True
                coordinator=self._background_mining
                engine=self.engine
                self._pair_calibration_cache=None
                candidate_executor=getattr(
                    self,"_candidate_feature_executor",None
                )
                self._candidate_feature_executor=None
            def release_workspaces():
                if coordinator is not None:
                    coordinator.wait()
                try:
                    with MINER_LOCK:
                        self._mining_workspaces.prune()
                        self._incremental_fpminer.prune()
                except BaseException:
                    # Process shutdown/dataset replacement must still release the
                    # scorer. A dirty cache cannot be reused after close.
                    pass
            if coordinator is not None:
                stopped=coordinator.close(wait=False)
            else:
                stopped=True
            if stopped:
                release_workspaces()
            else:
                threading.Thread(
                    target=release_workspaces,
                    name="recommendation-mining-workspace-cleanup",
                    daemon=True,
                ).start()
            engine.close()
            if candidate_executor is not None:
                candidate_executor.shutdown(wait=True,cancel_futures=True)

        def mine(self):
            if getattr(self,"serving_only",False):
                raise ValueError(
                    "serving-only scorers cannot mine; publish a new frozen model"
                )
                        # Construction and staged builds have no live scorer to protect.
            if self._background_mining is None:
                return self._mine_in_place()
            # A live Lab builds on a staged copy and adopts it only on success,
            # so a failure at any point leaves the serving state untouched.
            with self.lock:
                snapshot=self._capture_background_mining()
                staged=snapshot.payload
                try:
                    self._build_background_mining(snapshot)
                    if not self._promote_background_mining(snapshot,staged)["promoted"]:
                        raise RuntimeError("mined snapshot could not be promoted")
                    self.last_mining["execution"]="synchronous"
                    self.last_mining.pop("build_mode",None)
                    return self.last_mining
                finally:
                    self._dispose_background_mining(staged)

        def _mine_in_place(self):
            # Both PeTTa miner instances share the named recommendation scratch
            # space. Keep a metadata snapshot as well: if mining or clean-worker
            # compilation fails, the still-live old scorer and its model metadata
            # must remain one coherent version.
            with MINER_LOCK:
                snapshot={
                    "feature_vocabulary":self._feature_vocabulary,
                    "pair_feature_vocabulary":self._pair_feature_vocabulary,
                    "pair_categorical_labels":self._pair_categorical_labels,
                    "numeric_pair_encoders":self._numeric_pair_encoders,
                    "mined_rules":self.mined_rules,
                    "mined_output":self.mined_output,
                    "point_rule_sources":self._point_rule_sources,
                    "point_channel_sources":self._point_channel_sources,
                    "pair_rules":self.pair_rules,
                    "pair_rule_sources":self._pair_rule_sources,
                    "active_rule_ids":self._active_rule_ids,
                    "active_pair_rule_ids":self._active_pair_rule_ids,
                    "active_mining_workspace_plans":self._active_mining_workspace_plans,
                    "point_calibration_state":self._point_calibration_state,
                    "last_pair_mining":self.last_pair_mining,
                    "click_base_rate":self._click_base_rate,
                    "tie_break_stats":self._tie_break_stats,
                }
                try:
                    return self._mine_once()
                except BaseException:
                    self._feature_vocabulary=snapshot["feature_vocabulary"]
                    self._pair_feature_vocabulary=snapshot["pair_feature_vocabulary"]
                    self._pair_categorical_labels=snapshot["pair_categorical_labels"]
                    self._numeric_pair_encoders=snapshot["numeric_pair_encoders"]
                    self.mined_rules=snapshot["mined_rules"]
                    self.mined_output=snapshot["mined_output"]
                    self._point_rule_sources=snapshot["point_rule_sources"]
                    self._point_channel_sources=snapshot["point_channel_sources"]
                    self.pair_rules=snapshot["pair_rules"]
                    self._pair_rule_sources=snapshot["pair_rule_sources"]
                    self._active_rule_ids=snapshot["active_rule_ids"]
                    self._active_pair_rule_ids=snapshot["active_pair_rule_ids"]
                    self._active_mining_workspace_plans=snapshot[
                        "active_mining_workspace_plans"
                    ]
                    self._point_calibration_state=snapshot[
                        "point_calibration_state"
                    ]
                    self.last_pair_mining=snapshot["last_pair_mining"]
                    self._click_base_rate=snapshot["click_base_rate"]
                    self._tie_break_stats=snapshot["tie_break_stats"]
                    raise

        def _mine_once(self):
            started=time.perf_counter()
            retention=self._retained_mining_population()
            indexed_events=retention.records
            retention_audit=retention.audit.as_dict()
            self._rebuild_tie_break_stats(indexed_events)
            training_cases=self._mining_event_cases(indexed_events)
            if not training_cases: raise RuntimeError("negative sampling left no mining cases")
            training_events=[event for _case_id,event in training_cases]
            raw_rows=[(case_id,event,self.event_features(event))
                      for case_id,event in training_cases]
            selected_profile=self._point_feature_names()
            value_counts={feature:Counter(attrs.get(feature)
                                          for _case_id,_event,attrs in raw_rows
                                          if feature in attrs)
                          for feature in selected_profile}
            max_values=max(2,int(self.config["max_feature_values"]))
            vocabulary={}
            for feature,counts in value_counts.items():
                ranked=[value for value,count in counts.most_common()
                        if value is not None and count>=int(self.config["min_support"])]
                if not ranked: continue
                keep=set(ranked[:max_values])
                if any(value not in keep for value in counts): keep.add("other")
                vocabulary[feature]=keep
            self._feature_vocabulary=vocabulary
            feature_rows=[(case_id,event,self._bounded_features(attrs))
                          for case_id,event,attrs in raw_rows]
            workspace_sync=[]; workspace_plans=set()
            def sync_space(selected_features,depth):
                workspace_cases={}
                for case,event,attrs in feature_rows:
                    facts=[]
                    outcome="click" if event["action"] in POSITIVE else "skip"
                    for predicate in selected_features:
                        if predicate in attrs:
                            facts.append(
                                f'({predicate} {case} {self._metta_string(attrs[predicate])})'
                            )
                    facts.append(f'(engagement {case} {json.dumps(outcome)})')
                    workspace_cases[case]=tuple(facts)
                plan_key=self._mining_workspace_plan(
                    "point",selected_features,depth,"sampled_discovery"
                )
                synced=self._mining_workspaces.sync(plan_key,workspace_cases)
                workspace_plans.add(plan_key); workspace_sync.append(synced.as_dict())
                return synced,plan_key,workspace_cases

            active_features=[feature for feature in selected_profile if feature in vocabulary]
            plan=[(tuple(active_features),2)] if active_features else []
            raw=[]; fpminer_incremental=[]
            for selected_features,depth in plan:
                synced,plan_key,workspace_cases=sync_space(selected_features,depth)
                mined=self._mine_incremental_workspace(
                    synced,plan=plan_key,cases=workspace_cases,
                    features=selected_features,depth=depth,
                    min_support=int(self.config["min_support"]),
                    retention_units=retention.unit_ids,
                    retention_audit=retention_audit,workspace_kind="point",
                )
                raw.extend(mined.output)
                fpminer_incremental.append(mined.audit.as_dict())
            rules=parse_rules([str(v) for v in raw],features=tuple(dict.fromkeys((*FEATURES,*self._declared_context_features))))
            target_search=None
            if not rules: raise RuntimeError("MeTTa miner produced no usable rules")
            self.mined_output=[str(v) for v in raw]
            # Negative sampling is a search-time optimization only.  Re-estimate
            # every mined rule in MeTTa on a separate complete-population space;
            # sampled prevalence must never enter its compiled CTV or quality.
            population_cases={}
            for event_index,event in indexed_events:
                case=f"point_population_{event_index}"
                attrs=self._bounded_features(self.event_features(event))
                facts=[
                    f'({predicate} {case} {self._metta_string(attrs[predicate])})'
                    for predicate in active_features if predicate in attrs
                ]
                outcome="click" if event["action"] in POSITIVE else "skip"
                facts.append(f'(engagement {case} {json.dumps(outcome)})')
                population_cases[case]=tuple(facts)
            calibration_plan=self._mining_workspace_plan(
                "point_calibration",tuple(active_features),1,
                "complete_retained_population",
            )
            calibration_sync=self._mining_workspaces.sync(
                calibration_plan,population_cases
            )
            workspace_plans.add(calibration_plan)
            workspace_sync.append(calibration_sync.as_dict())
            evidence_k=float(self.config["ctv_evidence_k"])
            population_hashes={
                case:hashlib.sha256(json.dumps(
                    facts,ensure_ascii=False,separators=(",",":"),
                ).encode("utf-8")).hexdigest()
                for case,facts in population_cases.items()
            }
            previous_calibration=self._point_calibration_state
            previous_hashes=(previous_calibration or {}).get("case_hashes",{})
            previous_rules=(previous_calibration or {}).get("rules",{})
            reusable=(
                previous_calibration is not None
                and previous_calibration.get("evidence_k")==evidence_k
                and set(previous_hashes)<=set(population_hashes)
                and all(population_hashes[case]==fingerprint
                        for case,fingerprint in previous_hashes.items())
            )
            appended_cases={
                case:population_cases[case]
                for case in population_hashes.keys()-previous_hashes.keys()
            } if reusable else {}
            current_keys={
                (tuple(rule["premises"]),rule["target"]):rule for rule in rules
            }
            existing_rules=[
                rule for key,rule in current_keys.items() if key in previous_rules
            ] if reusable else []
            new_rules=[
                rule for key,rule in current_keys.items() if key not in previous_rules
            ] if reusable else list(rules)
            calibrated={}; calibration_queries=0
            delta_sync=None
            if existing_rules and appended_cases:
                delta_plan=self._mining_workspace_plan(
                    "point_calibration_delta",tuple(active_features),1,
                    "new_complete_cases",
                )
                delta_sync=self._mining_workspaces.sync(delta_plan,appended_cases)
                workspace_plans.add(delta_plan)
                prior_by_id={
                    rule["id"]:previous_rules[
                        (tuple(rule["premises"]),rule["target"])
                    ].for_rule(rule["id"])
                    for rule in existing_rules
                }
                updated,queries=update_point_rules(
                    self.petta,delta_space=delta_sync.space,
                    rules=existing_rules,previous=prior_by_id,
                    evidence_k=evidence_k,
                )
                calibrated.update(updated); calibration_queries+=queries
            elif existing_rules:
                calibrated.update({
                    rule["id"]:previous_rules[
                        (tuple(rule["premises"]),rule["target"])
                    ].for_rule(rule["id"])
                    for rule in existing_rules
                })
            if new_rules:
                newly_calibrated,queries=calibrate_point_rules(
                    self.petta,space=calibration_sync.space,rules=new_rules,
                    evidence_k=evidence_k,
                )
                calibrated.update(newly_calibrated); calibration_queries+=queries
            calibration_mode=(
                "full" if not reusable else
                "delta_updated" if appended_cases else "reused"
            )
            staged_calibration_state={
                "case_hashes":population_hashes,
                "evidence_k":evidence_k,
                "rules":{
                    key:calibrated[rule["id"]]
                    for key,rule in current_keys.items()
                },
            }
            population_result=calibrated[rules[0]["id"]]
            n=population_result.population_size
            target_total=population_result.target_support
            if n!=len(indexed_events):
                raise RuntimeError(
                    "MeTTa calibration population disagrees with retained cases"
                )
            sample_target_total=sum(event["action"] in POSITIVE for event in training_events)
            base_rate=population_result.base_rate
            for rule in rules:
                mined_support=rule["support"]
                result=calibrated[rule["id"]]
                if result.population_size!=n or result.target_support!=target_total:
                    raise RuntimeError(
                        "MeTTa returned inconsistent calibration populations"
                    )
                rule.update(result.as_rule_update(),mined_support=mined_support)
            def rule_order(rule):
                return (
                    -rule["quality"],-rule["specificity"],
                    -rule["support"],rule["premises"],
                )
            rules.sort(key=rule_order)
            max_rules=int(self.config["max_rules"])
            if len(rules)>max_rules:
                # When the budget can represent them, keep a backoff layer from
                # every mined depth before filling by global quality order.
                depths=sorted({rule["specificity"] for rule in rules})
                quota,extra=divmod(max_rules,len(depths))
                selected=[]; selected_keys=set()
                for index,depth in enumerate(depths):
                    take=quota+(index<extra)
                    for rule in (candidate for candidate in rules if candidate["specificity"]==depth):
                        if take<=0: break
                        key=(rule["premises"],rule["target"])
                        selected.append(rule); selected_keys.add(key); take-=1
                for rule in rules:
                    if len(selected)>=max_rules: break
                    key=(rule["premises"],rule["target"])
                    if key not in selected_keys:
                        selected.append(rule); selected_keys.add(key)
                rules=sorted(selected,key=rule_order)
            rule_sources=[]; point_channel_sources=[]; point_compiled_ids=set()
            for index,rule in enumerate(rules,1):
                rule["id"]=f"mined_{index}"
                terms=[f'({p.title()} $case {self._metta_string(v)})' for p,v in rule["premises"]]
                premise=terms[0] if len(terms)==1 else f"(And {' '.join(terms)})"
                ctv=f'(CTV (STV {rule["strength"]} {rule["confidence"]}) (STV {rule["negative_strength"]} {rule["negative_confidence"]}))'
                shared_source=(
                    f'(: {rule["id"]} (Implication {premise} '
                    f'(Engagement $case {json.dumps(rule["target"])})) {ctv})'
                )
                rule_sources.append(shared_source)

                # Weighted aggregation needs every applicable mined rule, whereas
                # one bounded query against the shared Engagement target returns
                # only the revision representative reached before its search budget
                # expires. Compile an additional isolated channel for each rule.
                # Max/hybrid continue to query the unchanged shared target above.
                channel=f'point_{rule["id"]}'
                variant_id=f"point_variant_{index}"
                decision_id=f"point_decision_rule_{index}"
                encoded_rule=json.dumps(rule["id"])
                encoded_channel=json.dumps(channel)
                mined_signal=(
                    f'(MinedPointPreference $case {encoded_rule} '
                    f'{encoded_channel})'
                )
                point_signal=(
                    f'(PointSignal $case {encoded_rule} {encoded_channel})'
                )
                variant_source=(
                    f'(: {variant_id} (Implication {premise} {mined_signal}) '
                    f'{ctv})'
                )
                decision_source=(
                    f'(: {decision_id} (Implication {mined_signal} '
                    f'{point_signal}) '
                    '(CTV (STV 1.0 1.0) (STV 0.0 1.0)))'
                )
                point_channel_sources.extend((variant_source,decision_source))
                point_compiled_ids.update((rule["id"],variant_id,decision_id))
                rule["point_variant_id"]=variant_id
                rule["point_decision_id"]=decision_id
                rule["point_proof_channel_id"]=channel
                rule["point_proof_factorization"]={
                    "schema":"isolated_extensional_point_channel_v1",
                    "case_variable":"$case",
                    "premise_tv":[1.0,1.0],
                    "single_channel_producer":True,
                    "rule_id":rule["id"],
                    "variant_id":variant_id,
                    "decision_id":decision_id,
                    "proof_channel_id":channel,
                    "premises":[list(item) for item in rule["premises"]],
                    "rule_source_sha256":hashlib.sha256(
                        variant_source.encode("utf-8")
                    ).hexdigest(),
                    "decision_source_sha256":hashlib.sha256(
                        decision_source.encode("utf-8")
                    ).hexdigest(),
                }
            pair_mining=self._mine_pairwise(
                indexed_events=indexed_events,retention=retention
            )
            pair_workspace_plans={
                item["plan"] for item in pair_mining.get("workspace_sync",[])
            }
            active_workspace_plans=frozenset(
                workspace_plans | pair_workspace_plans
            )
            retained_relational_proofs=self._retained_live_relational_proofs()
            # Retraction by proof name is process-global in the MeTTa runtime and a
            # second KB still shares all compiled rule indexes. Install one complete
            # point+pair snapshot in a fresh process instead. The old worker stays
            # live until this compilation succeeds, so a failed remine cannot leave
            # the scorer half-retracted.
            self.engine.replace([
                *rule_sources,*point_channel_sources,
                *self._pair_rule_sources,*LIVE_NEGATIVE_RULE_SOURCES,
            ])
            self._point_rule_sources=rule_sources
            self._point_channel_sources=point_channel_sources
            self._active_rule_ids=point_compiled_ids; self.mined_rules=rules
            self._active_mining_workspace_plans=active_workspace_plans
            self._point_calibration_state=staged_calibration_state
            self._click_base_rate=base_rate
            self._loaded_candidates.clear(); self._loaded_pairs.clear()
            self._loaded_point_channels.clear()
            self._point_channel_proof_cache.clear()
            self._point_channel_templates.clear()
            self._point_query_calls=0; self._point_query_roots=0
            self._point_pruned_query_roots=0
            self._point_channel_activations=0
            self._point_reused_channel_activations=0
            self._last_point_completeness={}
            self._last_point_cache_stats={}
            self._loaded_pair_channels.clear(); self._pair_channel_proof_cache.clear()
            self._pair_channel_templates.clear()
            self._pair_case_attrs.clear(); self._pair_proof_cache.clear(); self._pair_margin_cache.clear()
            self._pair_proof_origins.clear()
            self._relational_feature_cache.clear()
            self._loaded_relational_statements.clear()
            self._live_relational_proof_ledger=retained_relational_proofs
            self._candidate_relational_proof_refs.clear()
            self._relational_query_calls=0
            self._relational_query_roots=0
            self.pending_events=0; self.version+=1; self.feed_cache.clear(); self._proof_cache.clear(); self.last_mined_at=time.time()
            if self._background_mining is not None:
                # Explicit/configuration mines cover every event visible to this ModelLifecycleMixin.
                # A concurrently staged background artifact will fail its version
                # check and be disposed rather than overwriting this newer snapshot.
                self._last_mined_event_sequence=self._event_sequence
            workspace_prune={"removed":[],"error":None,"deferred":True}
            if not self._staged_background_build:
                workspace_prune={
                    **self._prune_mining_workspace_cache(),"deferred":False,
                }
            serving_prewarm=self._prewarm_serving_channels()
            result={"rules":len(rules),"cases":len(training_events),"source_cases":n,
                    "positives":sample_target_total,"negatives":len(training_events)-sample_target_total,
                    "source_positives":target_total,"source_negatives":n-target_total,
                    "online_negative_sampling":self._online_negative_sampling_audit(
                        training_cases,indexed_events
                    ),
                    "retention":retention_audit,
                    "sample_base_rate":round(sample_target_total/len(training_events),8),
                    "base_rate":round(base_rate,8),"depths":list(range(2,int(self.config["conjunctions"])+1)),
                    "feature_vocabulary":{feature:len(values) for feature,values in vocabulary.items()},
                    "rules_by_premises":dict(sorted(Counter(rule["specificity"] for rule in rules).items())),
                    "point_proof_channels":len(rules),
                    "point_proof_factorization":{
                        "enabled":True,
                        "serving_mode":"weighted_aggregation",
                        "mode":"alpha_normalized_isolated_channels",
                        "safety_contract":"isolated_extensional_point_channel_v1",
                        "maximum_templates":len(rules),
                        "host_applicability":"exact categorical premise join",
                        "reasoner_role":"two-hop channel proof and inferred STV",
                    },
                    "miner_calls":len(plan),"miner_strategy":"petta_conditional_seed_only",
                    "fpminer_query_calls":sum(
                        item["miner_calls"] for item in fpminer_incremental
                    ),
                    "fpminer_incremental":fpminer_incremental,
                    "workspace_mode":MINING_WORKSPACE_MODE,
                    "workspace_sync":workspace_sync,
                    "workspace_plans":len(active_workspace_plans),
                    "workspace_prune":workspace_prune,
                    "full_structure_research":any(
                        item.get("full_structure_research",False)
                        for item in fpminer_incremental
                    ),
                    "full_population_ctv_estimation":True,
                    "full_population_calibration":{
                        "executor":"petta",
                        "workspace_mode":calibration_sync.mode,
                        "statistics_mode":calibration_mode,
                        "delta_workspace_mode":(
                            delta_sync.mode if delta_sync is not None else None
                        ),
                        "appended_cases":len(appended_cases),
                        "population_cases":n,
                        "candidate_rules":len(calibrated),
                        "delta_rules":(
                            len(existing_rules) if appended_cases else 0
                        ),
                        "backfilled_rules":len(new_rules),
                        "query_calls":calibration_queries,
                    },
                    "ctv_evidence_k":float(self.config["ctv_evidence_k"]),
                    "fpminer_min_support":int(self.config["min_support"]),
                    "fpminer_support_unit":"raw_point_case",
                    "target_min_support":None,
                    "target_support_unit":None,
                    "target_search":target_search,"pairwise":pair_mining,
                    "serving_prewarm":serving_prewarm,
                    "seconds":round(time.perf_counter()-started,3),"version":self.version}
            self.last_mining=result
            return result


    return ModelLifecycleMixin
