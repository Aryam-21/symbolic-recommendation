"""Real fpMiner discovery and PeTTa weighted calibration on counted cells."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
import rfc8785
from petta import PeTTa

from recommendation.integrations.counted_mining import mine_counted, validate_request


def request():
    dataset = {
        'schema_version': 'mindplex-counted-opportunities.v2',
        'dataset_id': '11111111-1111-4111-8111-111111111111',
        'observation_window': {'from': '2026-11-01T00:00:00.000Z',
                               'through': '2026-11-28T00:00:00.000Z',
                               'evaluated_at': '2026-11-30T00:00:00.000Z'},
        'selection_policy_version': 'first-opportunity-per-reader-post.v1',
        'aggregation_policy_version': 'joint-opportunity-counts.v2',
        'outcome_policy_version': 'complete-feed-session-opens.v1',
        'negative_labels_certified': True, 'selection_limited': False,
        'cells': [
            {'format': 'article', 'topic_ids': [2, 3], 'category_ids': [7], 'opportunities': 60,
             'opened': 24, 'not_opened': 16, 'unknown': 20, 'distinct_readers': 20, 'labelled_readers': 20},
            {'format': 'video', 'topic_ids': [2], 'category_ids': [8], 'opportunities': 50,
             'opened': 12, 'not_opened': 28, 'unknown': 10, 'distinct_readers': 25, 'labelled_readers': 25},
        ],
    }
    return {'contract_version': 'mindplex-mining.v1', 'mining_run_id': 'mine-test',
            'mining_profile_version': 'example-counted-point.v1',
            'dataset_sha256': 'sha256:' + hashlib.sha256(rfc8785.dumps(dataset)).hexdigest(),
            'dataset': dataset, 'config': {'max_premises': 2, 'min_joint_support': 10, 'max_rules': 100},
            'limits': {'max_duration_ms': 300000}}


def rehash(value):
    value['dataset_sha256'] = 'sha256:' + hashlib.sha256(rfc8785.dumps(value['dataset'])).hexdigest()
    return value


def test_validation_refuses_inconsistent_or_unsettled_input():
    original = request()
    assert validate_request(original) == {'labelled_opportunities': 80, 'opened': 36,
                                           'not_opened': 44, 'unknown_excluded': 30}
    variants = []
    data = deepcopy(original); data['dataset']['cells'][0]['unknown'] = 21; variants.append(rehash(data))
    data = deepcopy(original); data['dataset']['cells'][0]['distinct_readers'] = 9; variants.append(rehash(data))
    data = deepcopy(original); data['dataset']['negative_labels_certified'] = False; variants.append(rehash(data))
    data = deepcopy(original); data['dataset']['observation_window']['evaluated_at'] = '2026-11-28T01:00:00Z'; variants.append(rehash(data))
    data = deepcopy(original); data['dataset']['cells'].append(deepcopy(data['dataset']['cells'][0])); variants.append(rehash(data))
    data = deepcopy(original); data['dataset']['cells'][0]['opened'] = 23; variants.append(data)
    for item in variants:
        with pytest.raises(ValueError):
            validate_request(item)


def test_backend_policy_requires_distinct_labelled_readers():
    data = request()
    dataset = data['dataset']
    dataset['aggregation_policy_version'] = 'joint-opportunity-counts.v2'
    dataset['outcome_policy_version'] = 'complete-feed-session-opens.v1'
    for cell in dataset['cells']:
        cell['labelled_readers'] = cell['distinct_readers']
    # Unknown-only readers count as distinct, not as labelled evidence.
    dataset['cells'][0]['distinct_readers'] = 30
    assert validate_request(rehash(data))['labelled_opportunities'] == 80
    unsafe = deepcopy(data)
    unsafe['dataset']['cells'][0]['labelled_readers'] = 9
    with pytest.raises(ValueError, match='labelled readers'):
        validate_request(rehash(unsafe))
    unsafe = deepcopy(data)
    del unsafe['dataset']['cells'][0]['labelled_readers']
    with pytest.raises(ValueError, match='cell fields'):
        validate_request(rehash(unsafe))
    unsafe = deepcopy(data)
    unsafe['dataset']['outcome_policy_version'] = 'example-certified-open-window.v1'
    with pytest.raises(ValueError, match='policy combination'):
        validate_request(rehash(unsafe))

    legacy = request()
    legacy['dataset']['schema_version'] = 'mindplex-counted-opportunities.v1'
    legacy['dataset']['aggregation_policy_version'] = 'example-certified-joint-counts.v2'
    legacy['dataset']['outcome_policy_version'] = 'example-certified-open-window.v1'
    for cell in legacy['dataset']['cells']:
        del cell['labelled_readers']
    assert validate_request(rehash(legacy))['labelled_opportunities'] == 80
    legacy['dataset']['aggregation_policy_version'] = 'joint-opportunity-counts.v2'
    legacy['dataset']['outcome_policy_version'] = 'complete-feed-session-opens.v1'
    assert validate_request(rehash(legacy))['labelled_opportunities'] == 80


def test_shared_v2_dataset_hash_and_legacy_meaning():
    example = json.loads((Path(__file__).resolve().parents[1] / 'fixtures/mining-counted-v2.json').read_text())
    data = request()
    data['dataset'] = example['dataset']
    data['dataset_sha256'] = example['dataset_sha256']
    assert validate_request(data) == {'labelled_opportunities': 80, 'opened': 36,
                                      'not_opened': 44, 'unknown_excluded': 30}
    bad = deepcopy(data)
    bad['dataset']['schema_version'] = 'mindplex-counted-opportunities.v1'
    with pytest.raises(ValueError):
        validate_request(rehash(bad))


def test_shared_response_fixture_matches_signed_native_bundle():
    from recommendation.integrations.publication_service import verify_bundle
    fixture = json.loads((Path(__file__).resolve().parents[1] / 'fixtures/mining-result-v1.json').read_text())
    example = json.loads((Path(__file__).resolve().parents[1] / 'fixtures/mining-counted-v2.json').read_text())
    result = fixture['result']
    assert fixture['dataset_sha256'] == result['provenance']['dataset_sha256'] == example['dataset_sha256']
    assert result['calibration_parameters'] == {'evidence_k': 800, 'base_rate': 0.45}
    assert result['retained_rule_rows']
    verify_bundle(result['runtime_bundle'], b'example-only-signing-key-32-bytes', 'example-owner')


def test_actual_miner_calibrates_full_weighted_population():
    petta = PeTTa()
    base = Path(__file__).resolve().parents[2] / 'miner'
    for path in ('helpers.metta', 'fpMiner.metta', 'countedCalibration.metta'):
        petta.load_metta_file(str(base / path))
    result = mine_counted(petta, request())
    assert result['population']['labelled_opportunities'] == 80
    rules = {tuple((p['feature'], p['value']) for p in r['premises']): r for r in result['candidate_rules']}
    rule = rules[(('format', 'article'),)]
    assert rule['evidence'] == {'antecedent_count': 40, 'opened_count': 24}
    assert rule['calibration']['matched']['strength'] == pytest.approx(0.6)
    assert rule['calibration']['unmatched']['strength'] == pytest.approx(0.3)
    assert rule['calibration']['matched']['confidence'] == pytest.approx(40 / 840)
    # A membership shared by both cells counts each opportunity once.
    assert rules[(('topic', '2'),)]['evidence'] == {'antecedent_count': 80, 'opened_count': 36}
    conjunction = rules[(('category', '7'), ('format', 'article'))]
    assert conjunction['evidence'] == {'antecedent_count': 40, 'opened_count': 24}
    assert all(len({p['feature'] for p in r['premises']}) == len(r['premises']) for r in result['candidate_rules'])
    limited = request(); limited['config']['min_joint_support'] = 25
    filtered = mine_counted(petta, limited)
    assert all(r['evidence']['opened_count'] >= 25 for r in filtered['candidate_rules'])
    limited['config']['min_joint_support'] = 100
    assert mine_counted(petta, limited)['candidate_rules'] == []


def test_counted_rules_compile_into_native_scoring_model(tmp_path):
    from recommendation.app.server import Lab, fixture
    from recommendation.integrations.counted_mining import build_model
    from recommendation.integrations.rule_artifacts import prepare_source_rows, _validate_native_model
    from recommendation.integrations.grounded_rank import validate_grounded_model

    petta = PeTTa()
    base = Path(__file__).resolve().parents[2] / 'miner'
    for path in ('helpers.metta', 'fpMiner.metta', 'countedCalibration.metta'):
        petta.load_metta_file(str(base / path))
    result = mine_counted(petta, request())
    lab = Lab(data=fixture())
    try:
        template = lab.serving_model()
    finally:
        lab.close()
    model = build_model(result, template, version=7)
    assert model['source_rule_version'] == 7
    assert len(model['point_rules']) == len(result['candidate_rules']) + len(model['global_mining']['retained_rule_ids'])
    assert model['pair_rules'] == []
    validate_grounded_model(model)
    rows = prepare_source_rows(model, version=7)
    assert len(rows) == len(model['point_rules'])
    assert all(row['ruleStatus'] == 'candidate' and row['ruleVersion'] == 7 for row in rows)
    _validate_native_model(model)
    import os
    dsn = os.environ.get('RECOMMENDATION_RECEIPT_TEST_DSN')
    if dsn:
        import psycopg
        from recommendation.integrations.rule_artifacts import RuleArtifacts
        catalog = RuleArtifacts(dsn)
        catalog.initialize()
        active_rows = []
        with psycopg.connect(dsn) as connection:
            for index, row in enumerate(rows, 1):
                strength, confidence = connection.execute('SELECT %s::real::double precision, %s::real::double precision',
                    (row['stvStrength'], row['stvConfidence'])).fetchone()
                active_rows.append({**row, 'id': str(index), 'namespace': 'rules:global',
                    'ruleStatus': 'active', 'stvStrength': strength, 'stvConfidence': confidence})
        descriptor = catalog.publish(owner='counted-test', rows=active_rows, version=7, model=model,
            serializer_version='mindplex-serializer.v1', scoring_policy_version='grounded-balanced-rank.v2')
        assert catalog.get(owner='counted-test', artifact_id=descriptor['artifact_id'])[1] == model
    from recommendation.app.server import IsolatedPeTTaChainer
    from recommendation.integrations.grounded_rank import score_grounded
    from recommendation.integrations.rule_hash import scoring_input_hash
    from recommendation.tests.integration.test_scoring_contract import _request
    scoring, descriptor = _request()
    descriptor['version'] = scoring['rule_library']['version'] = 7
    descriptor['rule_count'] = scoring['hydration']['rules']['fact_count'] = len(rows)
    scoring['limits'] = {'execution_timeout_ms': 15000, 'max_derivations': 20000}
    scoring['input_hash'] = scoring_input_hash(scoring)
    engine = IsolatedPeTTaChainer()
    try:
        ranked = score_grounded(engine, request=scoring, descriptor=descriptor, model=model)
        assert ranked['rows'][0]['grounded_point_proofs']
        assert any(proof['fact_ids'] == ['2'] for proof in ranked['rows'][0]['grounded_point_proofs'])
    finally:
        engine.close()
    import json
    import subprocess
    import sys
    request_file, template_file = tmp_path / 'request.json', tmp_path / 'template.json'
    request_file.write_text(json.dumps(request()))
    template_file.write_text(json.dumps(template))
    completed = subprocess.run([sys.executable, '-m', 'recommendation.cli.mine_counted',
        '--request', str(request_file), '--template', str(template_file), '--version', '7'],
        capture_output=True, text=True, timeout=100)
    assert completed.returncode == 0, completed.stderr
    output = json.loads(completed.stdout)
    assert output['state'] == 'succeeded'
    assert output['result']['population'] == result['population']
    assert output['result']['runtime_bundle']['model']['model_sha256'] == model['model_sha256']
    limited = request()
    limited['limits']['max_duration_ms'] = 1
    request_file.write_text(json.dumps(limited))
    timed = subprocess.run([sys.executable, '-m', 'recommendation.cli.mine_counted',
        '--request', str(request_file), '--template', str(template_file), '--version', '7'],
        capture_output=True, text=True, timeout=10)
    assert timed.returncode != 0 and 'mining deadline expired' in timed.stderr
    assert not timed.stdout
