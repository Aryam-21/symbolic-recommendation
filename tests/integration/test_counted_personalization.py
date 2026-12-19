"""History rules must survive mining and be explicitly bound at publication."""
import hashlib
import json

import pytest

from recommendation.integrations.counted_mining import build_model
from recommendation.integrations.publication_service import _select_model
from recommendation.integrations.rule_artifacts import prepare_source_rows


def _template():
    ctv = '(CTV (STV 0.8 0.9) (STV 0.2 0.8))'
    rule = {'id': 'history_1', 'premises': [['long_affinity', 'high']], 'target': 'click',
            'strength': 0.8, 'confidence': 0.9, 'negative_strength': 0.2, 'negative_confidence': 0.8,
            'specificity': 1, 'point_variant_id': 'point_variant_1',
            'point_decision_id': 'point_decision_rule_1', 'point_proof_channel_id': 'point_history_1'}
    premise = '(Long_Affinity $case "high")'
    signal = '(MinedPointPreference $case "history_1" "point_history_1")'
    model = {'schema': 'mindplex-symbolic-serving-model-v1', 'config': {}, 'point_rules': [rule],
             'compiled_point_rules': [f'(: history_1 (Implication {premise} (Engagement $case "click")) {ctv})'],
             'compiled_point_channels': [
                 f'(: point_variant_1 (Implication {premise} {signal}) {ctv})',
                 f'(: point_decision_rule_1 (Implication {signal} (PointSignal $case "history_1" "point_history_1")) '
                 '(CTV (STV 1.0 1.0) (STV 0.0 1.0)))']}
    model['model_sha256'] = hashlib.sha256(json.dumps(model, sort_keys=True, separators=(',', ':'),
                                           ensure_ascii=False).encode()).hexdigest()
    return model


def _result():
    return {'candidate_rules': [{'candidate_id': 'candidate_1', 'premises': [{'feature': 'format', 'value': 'article'}],
            'evidence': {'opened_count': 12, 'antecedent_count': 20},
            'calibration': {'matched': {'strength': 0.6, 'confidence': 0.8},
                            'unmatched': {'strength': 0.3, 'confidence': 0.7}}}],
            'calibration_parameters': {'base_rate': 0.4, 'evidence_k': 800},
            'provenance': {'mining_run_id': 'run', 'dataset_id': 'dataset'}}


def test_retained_history_rule_requires_an_explicit_source_binding():
    template = _template()
    model = build_model(_result(), template, version=7)
    assert model['point_rules'][0] == template['point_rules'][0]
    assert model['compiled_point_rules'][0] == template['compiled_point_rules'][0]
    assert model['global_mining']['template_model_sha256'] == template['model_sha256']
    assert model['global_mining']['retained_rule_ids'] == ['history_1']
    assert len(set(model['active_point_rule_ids'])) == 6  # no channel ID collision
    rows = prepare_source_rows(model, version=7)
    assert {row['subject'] for row in rows} == {'history_1', 'candidate_1'}
    with pytest.raises(ValueError, match='must be staged and bound'):
        _select_model(model, [{'rule_id': 'candidate_1'}], 7)
    selected = _select_model(model, [{'rule_id': 'history_1'}, {'rule_id': 'candidate_1'}], 7)
    assert {rule['id'] for rule in selected['point_rules']} == {'history_1', 'candidate_1'}


def test_mining_worker_exposes_rows_for_backend_staging(monkeypatch):
    import petta
    from recommendation.cli import mine_counted

    class FakePeTTa:
        def load_metta_file(self, _path):
            pass

    monkeypatch.setattr(petta, 'PeTTa', FakePeTTa)
    monkeypatch.setattr(mine_counted, 'mine_counted', lambda *_args: _result())
    monkeypatch.setattr(mine_counted, '_validate_native_model', lambda _model: None)
    request = {'contract_version': 'mindplex-mining.v1', 'mining_run_id': 'run',
               'mining_profile_version': 'example-counted-point.v1',
               'dataset': {'dataset_id': 'dataset'}, 'dataset_sha256': 'sha256:test'}
    result = mine_counted._worker(request, _template(), 7)['result']
    assert [row['subject'] for row in result['retained_rule_rows']] == ['history_1']
    assert result['retained_rule_rows'][0]['source'] == 'recommendation-template@v1'
    assert {r['id'] for r in result['runtime_bundle']['model']['point_rules']} == {'history_1', 'candidate_1'}


def test_retained_rule_changes_real_scores_for_opposite_histories():
    from recommendation.app.server import IsolatedPeTTaChainer
    from recommendation.integrations.grounded_rank import score_grounded
    from recommendation.integrations.rule_hash import scoring_input_hash
    from recommendation.tests.integration.test_mindplex_facts import _fact
    from recommendation.tests.integration.test_scoring_contract import _request

    model = build_model(_result(), _template(), version=7)
    request, descriptor = _request()
    descriptor['version'] = request['rule_library']['version'] = 7
    descriptor['rule_count'] = request['hydration']['rules']['fact_count'] = 2
    request['limits'] = {'execution_timeout_ms': 15000, 'max_derivations': 20000}
    request['user_facts'] = [_fact('10', 'user:7', 'Evaluation', 'user:7', 'viewed', 'post:9', 1, 1)]
    request['hydration']['history_content'].update(fact_count=1, selected_fact_count=1, selected_post_ids=['9'])
    engine = IsolatedPeTTaChainer()
    try:
        scores = []
        for topic in ('topic:3', 'topic:4'):
            request['history_content_facts'] = [_fact('11', 'content', 'Inheritance', 'post:9', None, topic, 1, 1)]
            request['input_hash'] = scoring_input_hash(request)
            scores.append(score_grounded(engine, request=request, descriptor=descriptor, model=model)['rows'][0])
        assert scores[0]['score'] > scores[1]['score']
        assert any(proof['rule_id'] == 'history_1' and {'2', '10', '11'} <= set(proof['fact_ids'])
                   for proof in scores[0]['grounded_point_proofs'])
        assert not any(proof['rule_id'] == 'history_1' for proof in scores[1]['grounded_point_proofs'])
    finally:
        engine.close()
