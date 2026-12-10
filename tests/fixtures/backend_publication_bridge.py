"""Native fixture for the opt-in backend/scorer rule-publication test."""
import hashlib
import json
import os
from pathlib import Path
import sys

from recommendation.integrations.rule_artifacts import RuleArtifacts, prepare_source_rows
from recommendation.integrations.scoring_response import POLICY, SERIALIZER


def main():
    action, directory = sys.argv[1], Path(sys.argv[2])
    if action == 'model':
        from recommendation.app.server import Lab, fixture
        data = fixture()
        labels = {'ai':'topic:3', 'science':'topic:4', 'climate':'topic:5', 'history':'topic:6'}
        for article in data['articles']:
            article['topic'] = labels[article['topic']]
        data['users'] = {user:[labels[value] for value in values] for user,values in data['users'].items()}
        lab = Lab(data=data)
        try:
            model = json.loads(json.dumps(lab.serving_model()))
        finally:
            lab.close()
        index = next(i for i,rule in enumerate(model['point_rules']) if rule['premises']==[['topic','topic:3']])
        rule, source = model['point_rules'][index], model['compiled_point_rules'][index]
        names = {rule['point_variant_id'], rule['point_decision_id']}
        model.update(point_rules=[rule], compiled_point_rules=[source],
            compiled_point_channels=[item for item in model['compiled_point_channels']
                                     if any(item.startswith(f'(: {name} ') for name in names)],
            active_point_rule_ids=[rule['id']], pair_rules=[], compiled_pair_rules=[], active_pair_rule_ids=[])
        payload = {key:value for key,value in model.items() if key != 'model_sha256'}
        model['model_sha256'] = hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',', ':'),
            ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        (directory/'model.json').write_text(json.dumps(model))
        (directory/'stage.json').write_text(json.dumps(prepare_source_rows(model,version=model['source_rule_version'])))
    elif action == 'second':
        model = json.loads((directory/'model.json').read_text())
        model['source_rule_version'] += 1
        payload = {key:value for key,value in model.items() if key != 'model_sha256'}
        model['model_sha256'] = hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',', ':'),
            ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        (directory/'model.json').write_text(json.dumps(model))
        (directory/'stage.json').write_text(json.dumps(prepare_source_rows(model,version=model['source_rule_version'])))
    elif action == 'publish':
        model = json.loads((directory/'model.json').read_text())
        reservation = json.loads((directory/'reservation.json').read_text())
        catalog = RuleArtifacts(os.environ['KNOWLEDGE_DATABASE_URL']); catalog.initialize()
        descriptor = catalog.publish(owner='bridge-test',rows=reservation['activeRows'],version=reservation['version'],
            model=model,serializer_version=SERIALIZER,scoring_policy_version=POLICY)
        (directory/'descriptor.json').write_text(json.dumps(descriptor))
    elif action == 'score':
        from recommendation.cli.evaluate_challenger import ScorerClient
        from recommendation.integrations.rule_hash import scoring_input_hash
        from recommendation.tests.integration.test_scoring_contract import _request
        descriptor = json.loads((directory/'descriptor.json').read_text())
        request,_ = _request()
        request.update(scoring_policy_version=POLICY, serializer_version=SERIALIZER,
                       input_policy_version='history-by-recency.v1')
        request['hydration']['history_content']['post_interactions'] = []
        request['rule_library'] = {key:descriptor[key] for key in ('namespace','version','artifact_id','sha256')}
        request['limits'] = {'execution_timeout_ms':15000,'max_derivations':20000}
        request['input_hash'] = scoring_input_hash(request)
        client = ScorerClient(os.environ['RECOMMENDATION_SCORER_URL'],os.environ['RECOMMENDATION_SCORER_TOKEN'])
        response = client.score(request,descriptor)
        assert response['results'][0]['status'] == 'proved'
        assert response['results'][0]['fired_rule_ids'] == descriptor['rule_ids']
    elif action == 'batch':
        import threading
        from http.server import ThreadingHTTPServer
        import urllib.request
        from recommendation.cli import mindplex_worker as worker
        from recommendation.tests.unit.integrations.test_mindplex import fixture
        payload = fixture()
        backend, token = os.environ['BRIDGE_BACKEND_URL'], os.environ['BRIDGE_BACKEND_TOKEN']
        scorer = worker.ActiveModelScorer(RuleArtifacts(os.environ['KNOWLEDGE_DATABASE_URL']), 'bridge-test', backend, token)
        try:
            try:
                with scorer.pin() as pinned:
                    old = pinned.score(payload)
                    assert old['snapshot']['ruleLibrary']['artifact_id'] == os.environ['BRIDGE_PREVIOUS_ID']
                    request = urllib.request.Request(backend + '/internal/symbolic-recommendation/rules/' +
                        os.environ['BRIDGE_NEW_VERSION'] + '/activate', method='POST', data=json.dumps({
                        'artifactId':os.environ['BRIDGE_NEW_ID'], 'approval':{'mode':'comparison',
                        'comparisonSha256':'sha256:'+'1'*64, 'incumbentArtifactId':os.environ['BRIDGE_PREVIOUS_ID']}}).encode(),
                        headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
                    with urllib.request.urlopen(request, timeout=15) as response:
                        assert response.status == 200
            except RuntimeError as error:
                assert 'changed during batch' in str(error)
            else:
                raise AssertionError('batch did not reject the concurrent promotion')
            with scorer.pin() as pinned:
                new = pinned.score(payload)
                assert new['snapshot']['ruleLibrary']['artifact_id'] == os.environ['BRIDGE_NEW_ID']
                assert new['ruleVersion'] == int(os.environ['BRIDGE_NEW_VERSION'])
                assert len(new['recommendations']) == 2
            worker.fetch_hydration = lambda *_args: payload
            server = ThreadingHTTPServer(('127.0.0.1',0), worker.handler_for(scorer,backend,token,'test-worker-token'))
            thread = threading.Thread(target=server.serve_forever,daemon=True); thread.start()
            try:
                request = urllib.request.Request(f'http://127.0.0.1:{server.server_port}/v1/batch',
                    data=b'{"userIds":[7]}', method='POST',
                    headers={'Authorization':'Bearer test-worker-token','Content-Type':'application/json'})
                with urllib.request.urlopen(request,timeout=60) as response:
                    result = json.load(response)['results'][0]
                assert result['error'] is None and result['result']['snapshot']['ruleLibrary']['artifact_id'] == os.environ['BRIDGE_NEW_ID']
            finally:
                server.shutdown(); server.server_close(); thread.join(timeout=5)
        finally:
            scorer.close()
    else:
        raise ValueError('unknown fixture action')


if __name__ == '__main__':
    main()
