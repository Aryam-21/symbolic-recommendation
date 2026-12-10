"""Compare two frozen artifacts on identical labelled historical slates."""
from copy import deepcopy
from datetime import datetime, timedelta
import hashlib
import math
import random
import re

import rfc8785

from ..integrations.rule_hash import scoring_input_hash
from ..integrations.scoring_contract import validate_slate
from ..integrations.scoring_response import validate_response

_TOKEN = re.compile(r'[A-Za-z0-9._:-]{1,120}\Z')


def _time(value):
    if not isinstance(value, str) or not value.endswith('Z'):
        raise ValueError('timestamps must be UTC ISO strings')
    try:
        return datetime.fromisoformat(value[:-1] + '+00:00')
    except ValueError as error:
        raise ValueError('invalid evaluation timestamp') from error


def _token(value):
    return isinstance(value, str) and bool(_TOKEN.fullmatch(value)) and value not in ('.', '..')


def validate_manifest(manifest):
    """Validate a caller-certified chronological snapshot; no data access occurs."""
    required = {'schema_version', 'evaluation_id', 'training_frozen_at', 'evaluation_start',
                'evaluation_end', 'outcomes_settled_at', 'outcome_policy_version', 'negative_labels_certified', 'slates'}
    if not isinstance(manifest, dict) or set(manifest) != required:
        raise ValueError('invalid evaluation manifest')
    if manifest['schema_version'] != 'mindplex-heldout-slates.v1' or not _token(manifest['evaluation_id']):
        raise ValueError('invalid evaluation identity or schema')
    if not _token(manifest['outcome_policy_version']):
        raise ValueError('invalid outcome policy')
    if manifest['negative_labels_certified'] is not True:
        raise ValueError('negative outcomes must be certified')
    frozen, start, end, settled = (_time(manifest[key]) for key in
        ('training_frozen_at', 'evaluation_start', 'evaluation_end', 'outcomes_settled_at'))
    if not (frozen < start < end and settled >= end + timedelta(hours=24)):
        raise ValueError('training and settled evaluation windows overlap')
    slates = manifest['slates']
    if not isinstance(slates, list) or not 1 <= len(slates) <= 5000:
        raise ValueError('invalid number of held-out slates')
    seen = set()
    for slate in slates:
        if (not isinstance(slate, dict) or set(slate) != {'impression_id','observed_at',
                'snapshot_recorded_at','request','outcomes','rule_hydration'} or not _token(slate['impression_id'])
                or slate['impression_id'] in seen):
            raise ValueError('invalid or duplicated impression')
        seen.add(slate['impression_id'])
        observed, captured = _time(slate['observed_at']), _time(slate['snapshot_recorded_at'])
        if not (start <= observed < end and captured <= observed):
            raise ValueError('snapshot must be recorded before its held-out impression')
        rule_reads = slate['rule_hydration']
        if not isinstance(rule_reads, dict) or set(rule_reads) != {'incumbent','challenger'}:
            raise ValueError('each artifact requires its pinned rule hydration metadata')
        for read in rule_reads.values():
            if (not isinstance(read, dict) or set(read) != {'query_version','watermark','data_watermark','fact_count','truncated'}
                    or read.get('truncated') is not False):
                raise ValueError('invalid rule hydration metadata')
        request, outcomes = slate['request'], slate['outcomes']
        if (not isinstance(request, dict) or not isinstance(request.get('user_id'), str)
                or not isinstance(outcomes, dict)):
            raise ValueError('invalid held-out request or outcomes')
        candidates = request.get('candidate_post_ids')
        if (not isinstance(candidates, list) or any(not isinstance(value, str) for value in candidates)
                or len(candidates) != len(set(candidates))
                or set(outcomes) != set(candidates)
                or any(value not in ('opened', 'not_opened', 'unknown') for value in outcomes.values())):
            raise ValueError('outcomes must cover the exact candidate slate')
        hydration = request.get('hydration', {})
        if not isinstance(hydration, dict):
            raise ValueError('invalid hydration')
        for name in ('user', 'candidate_content', 'history_content'):
            if not isinstance(hydration.get(name), dict) or _time(hydration[name].get('watermark')) > observed:
                raise ValueError('facts must be captured before the impression')
        selected = hydration.get('candidates', {})
        if not isinstance(selected, dict) or _time(selected.get('selected_at')) > observed:
            raise ValueError('candidate selection must precede the impression')
    try:
        encoded = rfc8785.dumps(manifest)
    except (TypeError, ValueError) as error:
        raise ValueError('manifest is not canonical JSON') from error
    if len(encoded) > 16 * 1024 * 1024:
        raise ValueError('evaluation manifest exceeds size limit')
    return 'sha256:' + hashlib.sha256(encoded).hexdigest()


def _request(slate, manifest, descriptor, role):
    request = deepcopy(slate['request'])
    request['rule_library'] = {key: descriptor[key] for key in ('namespace','version','artifact_id','sha256')}
    request['serializer_version'] = descriptor['serializer_version']
    request['scoring_policy_version'] = descriptor['scoring_policy_version']
    request['hydration']['rules'] = deepcopy(slate['rule_hydration'][role])
    if request['hydration']['rules']['fact_count'] != descriptor['rule_count']:
        raise ValueError('pinned rule hydration does not match artifact')
    request['score_run_id'] = 'evaluation-placeholder'
    request['input_hash'] = scoring_input_hash(request)
    seed = [manifest['evaluation_id'], slate['impression_id'], descriptor['artifact_id'], request['input_snapshot_id'], request['input_hash'], request['limits']]
    request['score_run_id'] = 'eval-' + hashlib.sha256(rfc8785.dumps(seed)).hexdigest()
    validate_slate(request, descriptor)
    return request


def _auc(results, outcomes):
    scores = {item['post_id']: item['score'] for item in results}
    positive = [scores[post] for post, outcome in outcomes.items() if outcome == 'opened']
    negative = [scores[post] for post, outcome in outcomes.items() if outcome == 'not_opened']
    if not positive or not negative:
        return None
    wins = math.fsum(1.0 if left > right else 0.5 if left == right else 0.0
                     for left in positive for right in negative)
    return wins / (len(positive) * len(negative))


def _validate_policy(policy):
    fields = {'schema_version', 'minimum_impressions', 'minimum_readers', 'minimum_coverage',
              'minimum_auc_delta', 'bootstrap_samples'}
    if not isinstance(policy, dict) or set(policy) != fields or policy['schema_version'] != 'mindplex-promotion-policy.v1':
        raise ValueError('invalid promotion policy')
    for name in ('minimum_impressions', 'minimum_readers', 'bootstrap_samples'):
        if type(policy[name]) is not int or policy[name] < 1:
            raise ValueError('invalid promotion policy count')
    if policy['minimum_readers'] < 2 or not 100 <= policy['bootstrap_samples'] <= 10000:
        raise ValueError('invalid promotion policy sampling')
    for name in ('minimum_coverage', 'minimum_auc_delta'):
        value = policy[name]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('invalid promotion policy threshold')


def _promotion_check(policy, compared, coverage, manifest_hash):
    """Evaluate a predeclared policy; this does not authorize activation."""
    clusters = {}
    for user, base, challenger in compared:
        total, count = clusters.get(user, (0.0, 0))
        clusters[user] = (total + challenger - base, count + 1)
    checks = {'minimum_impressions': len(compared) >= policy['minimum_impressions'],
              'minimum_readers': len(clusters) >= policy['minimum_readers'],
              'minimum_coverage': all(value[0] / value[1] >= policy['minimum_coverage']
                                      for value in coverage.values())}
    lower = None
    if len(clusters) >= 2:
        values = [clusters[key] for key in sorted(clusters)]
        rng = random.Random(int(manifest_hash[7:], 16))
        samples = []
        for _ in range(policy['bootstrap_samples']):
            chosen = rng.choices(values, k=len(values))
            samples.append(math.fsum(row[0] for row in chosen) / sum(row[1] for row in chosen))
        samples.sort()
        lower = samples[int(.025 * (len(samples) - 1))]
    checks['minimum_auc_delta'] = lower is not None and lower > policy['minimum_auc_delta']
    return {'policy': deepcopy(policy), 'policy_sha256': 'sha256:' + hashlib.sha256(rfc8785.dumps(policy)).hexdigest(),
            'eligible_readers': len(clusters), 'delta_lower_95_percentile': lower,
            'checks': checks, 'eligible_for_review': all(checks.values()),
            'meaning': 'Paired reader-cluster bootstrap is descriptive for the sampled population; human review and backend activation are separate.'}


def evaluate(manifest, incumbent, challenger, score, *, promotion_policy=None):
    """Score both artifacts on every identical slate and return paired macro AUC.

    `score(request, descriptor)` must invoke the real scorer; this function
    validates each native response. An error aborts the comparison, so a
    partially scored dataset cannot be mistaken for a complete evaluation.
    """
    manifest_hash = validate_manifest(manifest)
    if promotion_policy is not None:
        _validate_policy(promotion_policy)
    if incumbent.get('artifact_id') == challenger.get('artifact_id'):
        raise ValueError('incumbent and challenger must differ')
    compared, excluded, coverage = [], 0, {'incumbent': [0, 0], 'challenger': [0, 0]}
    readers, outcome_counts = set(), {'opened':0, 'not_opened':0, 'unknown':0}
    for slate in manifest['slates']:
        readers.add(slate['request']['user_id'])
        for outcome in slate['outcomes'].values():
            outcome_counts[outcome] += 1
        pair = []
        for name, descriptor in (('incumbent', incumbent), ('challenger', challenger)):
            request = _request(slate, manifest, descriptor, name)
            response = score(request, descriptor)
            validate_response(request, response, descriptor=descriptor)
            results = response['results']
            coverage[name][0] += sum(row['status'] == 'proved' for row in results)
            coverage[name][1] += len(results)
            pair.append(_auc(results, slate['outcomes']))
        if pair[0] is None:
            excluded += 1
        else:
            compared.append((slate['request']['user_id'], *pair))
    if not compared:
        raise ValueError('no impressions contain both opened and not-opened candidates')
    base = math.fsum(pair[1] for pair in compared) / len(compared)
    candidate = math.fsum(pair[2] for pair in compared) / len(compared)
    result = {'schema_version':'mindplex-heldout-comparison.v1', 'evaluation_id':manifest['evaluation_id'],
            'manifest_sha256':manifest_hash, 'outcome_policy_version':manifest['outcome_policy_version'],
            'incumbent_artifact_id':incumbent['artifact_id'], 'challenger_artifact_id':challenger['artifact_id'],
            'slates_scored':len(manifest['slates']), 'distinct_readers':len(readers),
            'outcome_counts':outcome_counts, 'ranking_metric':'macro_impression_score_auc_ties_half',
            'auc_impressions':len(compared),
            'auc_excluded_impressions':excluded, 'incumbent_macro_auc':base, 'challenger_macro_auc':candidate,
            'macro_auc_delta':candidate-base,
            'proof_coverage':{name: proved / total for name, (proved,total) in coverage.items()},
            'promotion_decision':'not_made',
            'limitations':['Snapshot timing and label certification are caller attestations',
                           'Logged-slate AUC does not establish online or counterfactual quality']}
    if promotion_policy is not None:
        result['promotion_review'] = _promotion_check(promotion_policy, compared, coverage, manifest_hash)
    return result
