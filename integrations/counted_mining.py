"""Validation and PeTTa mining for the proposed counted global profile.

The wire profile is provisional. Counts are certified by the caller; structural
validation cannot establish that views or negatives were actually recorded.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import uuid

import rfc8785

_PROFILE = 'example-counted-point.v1'
_SCHEMAS = ('mindplex-counted-opportunities.v1', 'mindplex-counted-opportunities.v2')
_FEATURES = ('format', 'topic', 'subcategory')
_TOKEN = re.compile(r'[A-Za-z0-9._:-]{1,200}\Z')


class InsufficientLabelledData(ValueError):
    pass


def _object(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f'invalid {name} fields')
    return value


def _count(value, limit, name):
    if type(value) is not int or not 0 <= value <= limit:
        raise ValueError(f'invalid {name}')
    return value


def _date(value):
    if not isinstance(value, str) or not value.endswith('Z'):
        raise ValueError('timestamps must be UTC ISO strings')
    try:
        result = dt.datetime.fromisoformat(value[:-1] + '+00:00')
    except ValueError as error:
        raise ValueError('invalid timestamp') from error
    return result


def validate_request(request):
    """Validate the exact proposed wire shape and dataset digest."""
    _object(request, ('contract_version', 'mining_run_id', 'mining_profile_version',
                      'dataset_sha256', 'dataset', 'config', 'limits'), 'request')
    if request['contract_version'] != 'mindplex-mining.v1' or request['mining_profile_version'] != _PROFILE:
        raise ValueError('unsupported mining profile')
    run = request['mining_run_id']
    if not isinstance(run, str) or not _TOKEN.fullmatch(run) or run in ('.', '..'):
        raise ValueError('invalid run id')
    dataset = _object(request['dataset'], ('schema_version', 'dataset_id', 'observation_window',
        'selection_policy_version', 'aggregation_policy_version', 'outcome_policy_version',
        'negative_labels_certified', 'selection_limited', 'cells'), 'dataset')
    if dataset['schema_version'] not in _SCHEMAS:
        raise ValueError('unsupported dataset schema')
    identifier = dataset['dataset_id']
    try:
        if not isinstance(identifier, str) or str(uuid.UUID(identifier)) != identifier:
            raise ValueError
    except (ValueError, AttributeError):
        raise ValueError('invalid dataset id') from None
    if dataset['negative_labels_certified'] is not True or type(dataset['selection_limited']) is not bool:
        raise ValueError('uncertified negative labels or invalid selection flag')
    if dataset['selection_policy_version'] != 'first-opportunity-per-reader-post.v1':
        raise ValueError('unsupported selection_policy_version')
    policies = (dataset['aggregation_policy_version'], dataset['outcome_policy_version'])
    legacy = ('example-certified-joint-counts.v2', 'example-certified-open-window.v1')
    backend = ('joint-opportunity-counts.v2', 'complete-feed-session-opens.v1')
    if policies not in (legacy, backend):
        raise ValueError('unsupported aggregation or outcome policy combination')
    separate_readers = dataset['schema_version'] == _SCHEMAS[1]
    if separate_readers and policies != backend:
        raise ValueError('unsupported schema and policy combination')
    window = _object(dataset['observation_window'], ('from', 'through', 'evaluated_at'), 'observation window')
    start, end, evaluated = (_date(window[key]) for key in ('from', 'through', 'evaluated_at'))
    if not (start <= end <= evaluated and evaluated - start <= dt.timedelta(days=30)
            and evaluated - end >= dt.timedelta(hours=24)):
        raise ValueError('observation window must be bounded and settled')
    expected = 'sha256:' + hashlib.sha256(rfc8785.dumps(dataset)).hexdigest()
    if request['dataset_sha256'] != expected:
        raise ValueError('dataset hash mismatch')
    config = _object(request['config'], ('max_premises', 'min_joint_support', 'max_rules'), 'config')
    for name, low, high in (('max_premises', 1, 2), ('min_joint_support', 1, 20000), ('max_rules', 1, 1000)):
        if type(config[name]) is not int or not low <= config[name] <= high:
            raise ValueError(f'invalid {name}')
    limits = _object(request['limits'], ('max_duration_ms',), 'limits')
    if type(limits['max_duration_ms']) is not int or not 1 <= limits['max_duration_ms'] <= 300000:
        raise ValueError('invalid duration limit')
    cells = dataset['cells']
    if not isinstance(cells, list) or not 1 <= len(cells) <= 2000:
        raise ValueError('invalid cell count')
    seen = set()
    total = opened = negatives = unknown = 0
    for cell in cells:
        fields = ('format', 'topic_ids', 'category_ids', 'opportunities', 'opened',
                  'not_opened', 'unknown', 'distinct_readers')
        _object(cell, (*fields, 'labelled_readers') if separate_readers else fields, 'cell')
        fmt = cell['format']
        if not isinstance(fmt, str) or not _TOKEN.fullmatch(fmt):
            raise ValueError('invalid format')
        for field in ('topic_ids', 'category_ids'):
            values = cell[field]
            if (not isinstance(values, list) or any(type(v) is not int or not 1 <= v <= 2147483647 for v in values)
                    or values != sorted(set(values))):
                raise ValueError('invalid membership list')
        if len(cell['topic_ids']) + len(cell['category_ids']) > 32:
            raise ValueError('too many memberships')
        key = (fmt, tuple(cell['topic_ids']), tuple(cell['category_ids']))
        if key in seen:
            raise ValueError('duplicate feature combination')
        seen.add(key)
        for field in ('opportunities', 'opened', 'not_opened', 'unknown', 'distinct_readers'):
            _count(cell[field], 20000, field)
        if cell['opportunities'] != cell['opened'] + cell['not_opened'] + cell['unknown']:
            raise ValueError('invalid cell counts')
        labelled_readers = (cell['labelled_readers'] if separate_readers else cell['distinct_readers'])
        _count(labelled_readers, 20000, 'labelled_readers')
        if not 10 <= labelled_readers <= min(cell['distinct_readers'], cell['opened'] + cell['not_opened']):
            raise InsufficientLabelledData('insufficient distinct labelled readers')
        if cell['distinct_readers'] > cell['opportunities']:
            raise ValueError('distinct readers exceed opportunities')
        if separate_readers and cell['distinct_readers'] - labelled_readers > cell['unknown']:
            raise ValueError('unknown-only readers exceed unknown opportunities')
        total += cell['opportunities']; opened += cell['opened']
        negatives += cell['not_opened']; unknown += cell['unknown']
    if total > 20000:
        raise ValueError('opportunity limit exceeded')
    if not opened or not negatives:
        raise InsufficientLabelledData('both labelled classes are required')
    return {'labelled_opportunities': opened + negatives, 'opened': opened,
            'not_opened': negatives, 'unknown_excluded': unknown}


def cell_facts(cell, case):
    """Encode one representative case without multiplying its opportunities."""
    facts = [f'(format {case} {json.dumps(cell["format"])})']
    facts += [f'(topic {case} "topic:{value}")' for value in cell['topic_ids']]
    facts += [f'(subcategory {case} "category:{value}")' for value in cell['category_ids']]
    return facts


def mine_counted(petta, request, *, evidence_k=800.0):
    """Discover in fpMiner on cell witnesses and calibrate in PeTTa on counts.

    Each labelled cell contributes one witness, regardless of its weight. The
    miner's support floor is one, so every positive-support pattern remains a
    discovery candidate. Witness support and CTVs are never returned as evidence.
    This synchronous helper must be isolated and deadline-fenced by its caller.
    """
    from ..mining.petta_calibration import parse_point_calibrations
    from ..mining.rule_parser import parse_rules

    population = validate_request(request)
    if type(evidence_k) not in (int, float) or not 0 < evidence_k <= 1_000_000:
        raise ValueError('invalid evidence constant')
    space = '&counted_' + uuid.uuid4().hex
    petta.process_metta_string(f'!(bind! {space} (new-space))')
    facts = []
    for index, cell in enumerate(request['dataset']['cells']):
        case = f'cell_{index}'
        facts.extend(cell_facts(cell, case))
        facts.append(f'(case-count {case} {cell["opened"]} {cell["not_opened"]})')
        if cell['opened']:
            facts.append(f'(engagement {case} "click")')
        if cell['not_opened']:
            facts.append(f'(engagement {case} "skip")')
    try:
        for offset in range(0, len(facts), 512):
            batch = facts[offset:offset + 512]
            petta.process_metta_string(f'!(superpose ({" ".join(f"(add-atom {space} {fact})" for fact in batch)}))')
        found = {}
        for depth in range(2, request['config']['max_premises'] + 2):
            raw = petta.process_metta_string(f'!(frequency-pattern-miner {space} 1 {depth} "click" {evidence_k:.17g})')
            for rule in parse_rules([str(item) for item in (raw or [])], features=_FEATURES):
                premises = tuple(sorted(rule['premises']))
                if len(premises) != depth - 1 or len({feature for feature, _ in premises}) != len(premises):
                    continue
                found[premises] = rule
        candidates = []
        base_rate = None
        all_rows = f'(collapse (match {space} (case-count $case $p $n) ($p $n)))'
        for index, premises in enumerate(sorted(found), 1):
            identifier = f'candidate_{index}'
            clauses = ' '.join(f'({feature} $case {json.dumps(value, ensure_ascii=False)})'
                               for feature, value in premises)
            matching = f'(collapse (match {space} (, {clauses} (case-count $case $p $n)) ($p $n)))'
            raw = petta.process_metta_string(
                f'!(counted-calibrate {identifier} {matching} {all_rows} {len(premises)} {evidence_k:.17g})')
            calibration = parse_point_calibrations(raw or [], expected_ids=[identifier])[identifier]
            if (calibration.population_size != population['labelled_opportunities']
                    or calibration.target_support != population['opened']):
                raise RuntimeError('PeTTa calibration population mismatch')
            base_rate = calibration.base_rate
            if calibration.joint_support < request['config']['min_joint_support']:
                continue
            external = [{'feature': 'category' if name == 'subcategory' else name,
                         'value': value.split(':', 1)[1] if name in ('topic', 'subcategory') else value}
                        for name, value in premises]
            external.sort(key=lambda item: (item['feature'], item['value']))
            candidates.append({'candidate_id': identifier, 'premises': external, 'target': 'opened',
                'evidence': {'antecedent_count': calibration.antecedent_support,
                             'opened_count': calibration.joint_support},
                'calibration': {'matched': {'strength': calibration.strength, 'confidence': calibration.confidence},
                                'unmatched': {'strength': calibration.negative_strength,
                                              'confidence': calibration.negative_confidence}},
                '_quality': calibration.quality})
        candidates.sort(key=lambda item: (-item['_quality'], item['candidate_id']))
        candidates = candidates[:request['config']['max_rules']]
        for item in candidates:
            del item['_quality']
        return {'population': population, 'candidate_rules': candidates,
                'calibration_parameters': {'evidence_k': evidence_k, 'base_rate': base_rate},
                'provenance': {'mining_run_id': request['mining_run_id'],
                    'mining_profile_version': request['mining_profile_version'],
                    'dataset_id': request['dataset']['dataset_id'], 'dataset_sha256': request['dataset_sha256'],
                    'selection_policy_version': request['dataset']['selection_policy_version'],
                    'aggregation_policy_version': request['dataset']['aggregation_policy_version'],
                    'outcome_policy_version': request['dataset']['outcome_policy_version'],
                    'selection_limited': request['dataset']['selection_limited']}}
    finally:
        petta.process_metta_string(
            f'!(let $atom (superpose (collapse (match {space} $x $x))) (remove-atom {space} $atom))')


def build_model(result, template, *, version):
    """Compile a counted point model using a validated, frozen serving template.

    The returned model uses the existing scorer's native bundle schema. Its
    version may be reassigned before source rows are reserved and rehashed.
    """
    from copy import deepcopy
    from .rule_artifacts import _verify_model_digest

    if type(version) is not int or not 1 <= version <= 2147483647:
        raise ValueError('invalid rule version')
    _verify_model_digest(template)
    model = deepcopy(template)
    if model.get('schema') not in ('mindplex-symbolic-serving-model-v1', 'mindplex-symbolic-serving-model-v2'):
        raise ValueError('unsupported template schema')
    if not result['candidate_rules']:
        raise ValueError('zero-rule result cannot create a scoring model')
    unicode_strings = model.get('metta_string_encoding') == 'unicode'
    # Carry only portable history rules. Their source and CTV remain those of
    # the template; the content-only dataset cannot recalibrate them.
    history_features = {'recent_affinity', 'long_affinity'}
    compatible = history_features | {'format'}
    template_rules = template.get('point_rules', [])
    template_sources = template.get('compiled_point_rules', [])
    if len(template_rules) != len(template_sources):
        raise ValueError('invalid template point sources')
    retained = [(rule, source) for rule, source in zip(template_rules, template_sources)
                if rule.get('premises')
                and any(name in history_features for name, _ in rule['premises'])
                and all(name in compatible for name, _ in rule['premises'])
                and sum(name in history_features for name, _ in rule['premises']) == 1]
    point_rules = [deepcopy(rule) for rule, _ in retained]
    for rule in point_rules:
        rule['premises'] = [list(premise) for premise in rule['premises']]
    sources = [source for _, source in retained]
    retained_ids = {rule['id'] for rule in point_rules}
    channel_ids = {rule[key] for rule in point_rules for key in ('point_variant_id', 'point_decision_id')}
    channels = [source for source in template.get('compiled_point_channels', [])
                if any(source.startswith(f'(: {identifier} ') for identifier in channel_ids)]
    if len(channels) != len(channel_ids):
        raise ValueError('template history channels are incomplete')
    active = list(retained_ids | channel_ids)
    vocabulary = {}
    for rule in point_rules:
        for name, value in rule['premises']:
            vocabulary.setdefault(name, set()).add(value)
    for number, candidate in enumerate(result['candidate_rules'], 1):
        identifier = candidate['candidate_id']
        if not re.fullmatch(r'candidate_[1-9][0-9]*', identifier):
            raise ValueError('invalid candidate id')
        if identifier in retained_ids:
            raise ValueError('candidate ID conflicts with retained history rule')
        premises = []
        for item in candidate['premises']:
            name, value = item['feature'], item['value']
            feature = 'subcategory' if name == 'category' else name
            if feature not in _FEATURES or not isinstance(value, str):
                raise ValueError('invalid candidate premise')
            value = f'{name}:{value}' if name in ('topic', 'category') else value
            premises.append((feature, value))
            vocabulary.setdefault(feature, set()).add(value)
        if not premises or len({p for p, _ in premises}) != len(premises):
            raise ValueError('invalid candidate premises')
        evidence, calibration = candidate['evidence'], candidate['calibration']
        positive, negative = calibration['matched'], calibration['unmatched']
        rule = {'id': identifier, 'premises': [list(p) for p in premises], 'target': 'click',
                'support': evidence['opened_count'], 'joint_support': evidence['opened_count'],
                'antecedent_support': evidence['antecedent_count'], 'specificity': len(premises),
                'strength': positive['strength'], 'confidence': positive['confidence'],
                'negative_strength': negative['strength'], 'negative_confidence': negative['confidence'],
                'source': 'recommendation/miner/fpMiner.metta'}
        terms = [f'({name.title()} $case {json.dumps(value, ensure_ascii=not unicode_strings)})'
                 for name, value in premises]
        premise = terms[0] if len(terms) == 1 else f'(And {" ".join(terms)})'
        ctv = (f'(CTV (STV {rule["strength"]} {rule["confidence"]}) '
               f'(STV {rule["negative_strength"]} {rule["negative_confidence"]}))')
        sources.append(f'(: {identifier} (Implication {premise} (Engagement $case "click")) {ctv})')
        channel, variant, decision = (f'counted_point_{identifier}', f'counted_point_variant_{number}',
                                      f'counted_point_decision_{number}')
        if variant in channel_ids or decision in channel_ids:
            raise ValueError('candidate channel conflicts with retained history rule')
        signal = f'(MinedPointPreference $case {json.dumps(identifier)} {json.dumps(channel)})'
        point = f'(PointSignal $case {json.dumps(identifier)} {json.dumps(channel)})'
        variant_source = f'(: {variant} (Implication {premise} {signal}) {ctv})'
        decision_source = f'(: {decision} (Implication {signal} {point}) (CTV (STV 1.0 1.0) (STV 0.0 1.0)))'
        channels.extend((variant_source, decision_source)); active.extend((identifier, variant, decision))
        rule.update(point_variant_id=variant, point_decision_id=decision, point_proof_channel_id=channel,
            point_proof_factorization={'schema':'isolated_extensional_point_channel_v1',
                'case_variable':'$case', 'premise_tv':[1.0, 1.0], 'single_channel_producer':True,
                'rule_id':identifier, 'variant_id':variant, 'decision_id':decision,
                'proof_channel_id':channel, 'premises':[list(p) for p in premises],
                'rule_source_sha256':hashlib.sha256(variant_source.encode()).hexdigest(),
                'decision_source_sha256':hashlib.sha256(decision_source.encode()).hexdigest()})
        point_rules.append(rule)
    model.update(source_rule_version=version, point_rules=point_rules, pair_rules=[],
                 compiled_point_rules=sources, compiled_point_channels=channels, compiled_pair_rules=[],
                 active_point_rule_ids=sorted(active), active_pair_rule_ids=[],
                 feature_vocabulary={key:sorted(values) for key, values in vocabulary.items()},
                 pair_feature_vocabulary={}, pair_categorical_labels={}, numeric_pair_encoders={},
                 click_base_rate=result['calibration_parameters']['base_rate'],
                 tie_break_stats={})
    model['global_mining'] = {key: deepcopy(value) for key, value in result['provenance'].items()
                              if key != 'mining_run_id'}
    model['global_mining']['calibration_parameters'] = deepcopy(result['calibration_parameters'])
    model['global_mining']['retained_rule_ids'] = sorted(retained_ids)
    model['global_mining']['template_model_sha256'] = template['model_sha256']
    model['config']['feature_profile'] = 'mindplex_history' if retained_ids else 'mindplex_content'
    model['config']['ctv_evidence_k'] = result['calibration_parameters']['evidence_k']
    model.pop('model_sha256', None)
    model['model_sha256'] = hashlib.sha256(json.dumps(model, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    return model
