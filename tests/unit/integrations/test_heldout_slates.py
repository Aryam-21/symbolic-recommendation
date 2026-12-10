from copy import deepcopy

import pytest

from recommendation.evaluation.heldout_slates import evaluate, validate_manifest
from recommendation.tests.integration.test_mindplex_facts import _fact
from recommendation.tests.integration.test_scoring_contract import _request


def fixture():
    request, descriptor = _request()
    request['candidate_post_ids'] = ['1','2']
    request['candidate_content_facts'].append(_fact('3','content','Inheritance','post:2',None,'topic:2',1,1))
    request['hydration']['candidate_content']['fact_count'] = 2
    descriptor['rule_ids'] = ['mined_1']
    challenger = deepcopy(descriptor)
    challenger['artifact_id'] = 'sha256-' + 'b'*64
    challenger['sha256'] = 'sha256:' + 'b'*64
    slate = {'impression_id':'impression-1', 'observed_at':'2026-12-08T12:00:00Z',
             'snapshot_recorded_at':'2026-12-08T11:59:00Z', 'request':request,
             'outcomes':{'1':'opened','2':'not_opened'},
             'rule_hydration':{'incumbent':deepcopy(request['hydration']['rules']),
                               'challenger':deepcopy(request['hydration']['rules'])}}
    manifest = {'schema_version':'mindplex-heldout-slates.v1','evaluation_id':'evaluation-1',
        'training_frozen_at':'2026-12-06T00:00:00Z','evaluation_start':'2026-12-08T00:00:00Z',
        'evaluation_end':'2026-12-09T00:00:00Z','outcomes_settled_at':'2026-12-10T00:00:00Z',
        'outcome_policy_version':'certified-open.v1','negative_labels_certified':True,'slates':[slate]}
    return manifest,descriptor,challenger


def fake_score(request, descriptor):
    assert request['input_snapshot_id']=='snapshot-1'
    assert request['candidate_post_ids']==['1','2']
    good=descriptor['artifact_id'].endswith('b'*64)
    scores={'1':.8 if good else .2,'2':.2 if good else .8}
    ordered=sorted(scores,key=lambda key:-scores[key])
    results=[{'post_id':key,'rank':rank,'status':'no_proof','score':scores[key],
              'truth':{'strength':.5,'confidence':0},'inference_stv':None,
              'fired_rule_ids':[],'proofs':[],'proof_count':0,'explanations_truncated':False}
             for rank,key in enumerate(ordered,1)]
    keys=('contract_version','score_run_id','user_id','input_snapshot_id','input_hash','rule_library',
          'serializer_version','scoring_policy_version','input_policy_version')
    return {**{key:request[key] for key in keys},'status':'complete','engine':'native','truncated':False,
            'results':results,'diagnostics':{'input_fact_count':3,'serialized_statement_count':3,
            'candidates_scored':2,'derivations':0,'queue_ms':0,'serialization_ms':0,'reasoning_ms':0,'total_ms':0}}


def test_compares_same_slate_and_excludes_unlabelled_cases():
    manifest,base,candidate=fixture()
    unknown=deepcopy(manifest['slates'][0]); unknown['impression_id']='unknown'
    unknown['outcomes']['2']='unknown'; manifest['slates'].append(unknown)
    result=evaluate(manifest,base,candidate,fake_score)
    assert result['slates_scored']==2 and result['auc_impressions']==1 and result['auc_excluded_impressions']==1
    assert result['incumbent_macro_auc']==0 and result['challenger_macro_auc']==1
    assert result['macro_auc_delta']==1 and result['promotion_decision']=='not_made'
    assert result['proof_coverage']=={'incumbent':0,'challenger':0}
    assert result['manifest_sha256'].startswith('sha256:')


def test_rejects_temporal_leakage_and_incomplete_labels_before_scoring():
    manifest,base,candidate=fixture()
    invalid=deepcopy(manifest); invalid['training_frozen_at']=invalid['evaluation_start']
    with pytest.raises(ValueError,match='overlap'): validate_manifest(invalid)
    invalid=deepcopy(manifest); invalid['slates'][0]['snapshot_recorded_at']='2026-12-08T12:01:00Z'
    with pytest.raises(ValueError,match='before'): validate_manifest(invalid)
    invalid=deepcopy(manifest); invalid['slates'][0]['outcomes'].pop('2')
    with pytest.raises(ValueError,match='outcomes'): evaluate(invalid,base,candidate,fake_score)
    invalid=deepcopy(manifest); invalid['outcomes_settled_at']='2026-12-09T01:00:00Z'
    with pytest.raises(ValueError,match='settled'): validate_manifest(invalid)
    invalid=deepcopy(manifest); invalid['negative_labels_certified']=False
    with pytest.raises(ValueError,match='certified'): validate_manifest(invalid)
    invalid=deepcopy(manifest); invalid['slates'][0]['rule_hydration']['challenger']['fact_count']=2
    with pytest.raises(ValueError,match='hydration'): evaluate(invalid,base,candidate,fake_score)
    invalid=deepcopy(manifest); invalid['slates'][0]['request']['user_id']=[]
    with pytest.raises(ValueError,match='request'): validate_manifest(invalid)


def test_no_proof_or_failed_responses_cannot_be_misreported():
    manifest,base,candidate=fixture()
    def malformed(request,descriptor):
        response=fake_score(request,descriptor)
        response['truncated']=True
        return response
    with pytest.raises(ValueError,match='envelope'): evaluate(manifest,base,candidate,malformed)


def test_scorer_failure_aborts_comparison():
    manifest,base,candidate=fixture()
    calls=[]
    def failing(request,descriptor):
        calls.append(request['score_run_id'])
        if len(calls)==2:
            raise RuntimeError('scorer unavailable')
        return fake_score(request,descriptor)
    with pytest.raises(RuntimeError,match='unavailable'):
        evaluate(manifest,base,candidate,failing)
    assert len(calls)==2 and calls[0] != calls[1]


def test_predeclared_review_gate_uses_paired_reader_clusters():
    manifest,base,candidate=fixture()
    second=deepcopy(manifest['slates'][0]); second['impression_id']='impression-2'
    # Input facts are scoped to user 7; use a second impression for the
    # same reader to show that impressions alone cannot satisfy reader count.
    manifest['slates'].append(second)
    policy={'schema_version':'mindplex-promotion-policy.v1', 'minimum_impressions':2,
            'minimum_readers':2, 'minimum_coverage':0.0, 'minimum_auc_delta':0.0,
            'bootstrap_samples':100}
    review=evaluate(manifest,base,candidate,fake_score,promotion_policy=policy)['promotion_review']
    assert review['eligible_readers']==1 and not review['eligible_for_review']
    assert review['delta_lower_95_percentile'] is None

    # Make a second valid user-scoped request.
    second['request']['user_id']='8'
    for fact in second['request']['user_facts']:
        fact['namespace']='user:8'; fact['subject']='user:8'
    review=evaluate(manifest,base,candidate,fake_score,promotion_policy=policy)['promotion_review']
    assert review['eligible_for_review'] and review['delta_lower_95_percentile']==1
    assert review==evaluate(manifest,base,candidate,fake_score,promotion_policy=policy)['promotion_review']
    policy['minimum_coverage']=0.1
    assert not evaluate(manifest,base,candidate,fake_score,promotion_policy=policy)['promotion_review']['eligible_for_review']
    assert not evaluate(manifest,candidate,base,fake_score,promotion_policy={**policy,'minimum_coverage':0})['promotion_review']['eligible_for_review']


def test_invalid_policy_and_identical_artifacts_fail_before_scoring():
    manifest,base,candidate=fixture()
    def never(*_):
        raise AssertionError('must fail before scoring')
    with pytest.raises(ValueError,match='policy'):
        evaluate(manifest,base,candidate,never,promotion_policy={})
    with pytest.raises(ValueError,match='must differ'):
        evaluate(manifest,base,base,never)
