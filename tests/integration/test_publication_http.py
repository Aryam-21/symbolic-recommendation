"""Real counted mining, signed bundle and fenced artifact publication over HTTP."""
import copy
import http.client
import json
import threading
import time
from http.server import ThreadingHTTPServer

import psycopg
import pytest

from recommendation.integrations.publication_jobs import PublicationJobs
from recommendation.integrations.publication_service import JobDispatcher
from recommendation.integrations.rule_artifacts import RuleArtifacts, prepare_source_rows
from recommendation.integrations.rule_hash import source_facts_hash
from recommendation.integrations.scoring_receipts import ScoringReceipts
from recommendation.integrations.scoring_response import POLICY, SERIALIZER
from recommendation.cli.scoring_control import handler_for
from recommendation.tests.integration.test_counted_mining import request as mining_request
from recommendation.tests.integration.test_publication_jobs import jobs


@pytest.fixture
def service(jobs):
    from recommendation.app.server import Lab, fixture
    lab = Lab(data=fixture())
    try:
        template = lab.serving_model()
    finally:
        lab.close()
    artifacts = RuleArtifacts(jobs.dsn); artifacts.initialize()
    receipts = ScoringReceipts(jobs.dsn, deletion_key=b'local-test-deletion-key-32-bytes-ok'); receipts.initialize()
    token = 'separate-local-publish-token-32-bytes-test'
    key = b'local-bundle-signing-key-32-bytes-test'
    dispatcher = JobDispatcher(jobs, owner='test-owner', signing_key=key)
    server = ThreadingHTTPServer(('127.0.0.1',0), handler_for(artifacts=artifacts,receipts=receipts,
        owner='test-owner',token='local-scoring-service-token-32-bytes-test',jobs=jobs,
        publication_token=token,mining_template=template,signing_key=key))
    dispatcher.start()
    thread = threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    try:
        yield server.server_port, token, jobs, artifacts
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5); dispatcher.stop()


def call(service,method,path,body=None,key=None):
    port,token,_,_ = service
    connection=http.client.HTTPConnection('127.0.0.1',port,timeout=20)
    headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'}
    if key: headers['Idempotency-Key']=key
    try:
        connection.request(method,path,body=json.dumps(body) if body is not None else None,headers=headers)
        response=connection.getresponse()
        return response.status,json.loads(response.read())
    finally:
        connection.close()


def wait_terminal(service,path,timeout=100):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        status, value=call(service,'GET',path)
        assert status==200
        if value['state'] not in ('queued','running'):
            return value
        time.sleep(.25)
    raise AssertionError('job did not complete')


def test_real_mining_signed_bundle_and_atomic_build(service, tmp_path):
    req=mining_request(); req['mining_run_id']='native-mining-http'
    status, value=call(service,'POST','/v1/recommendation/mining-jobs',req,key=req['mining_run_id'])
    assert status==202 and value['state'] in ('queued','running')
    changed=copy.deepcopy(req); changed['config']['max_rules']=99
    assert call(service,'POST','/v1/recommendation/mining-jobs',changed,key=req['mining_run_id'])[0]==409
    path='/v1/recommendation/mining-jobs/'+req['mining_run_id']
    mined=wait_terminal(service,path)
    assert mined['state']=='succeeded', mined
    assert mined['result']['population']['opened']==36
    bundle=mined['result']['runtime_bundle']
    assert bundle['signature'].startswith('hmac-sha256:')
    from recommendation.integrations.publication_service import verify_bundle
    with pytest.raises(ValueError, match='different owner'):
        verify_bundle(bundle,b'local-bundle-signing-key-32-bytes-test','other-owner')
    replay=call(service,'POST','/v1/recommendation/mining-jobs',req,key=req['mining_run_id'])
    assert replay==(200,mined)
    model=json.loads(bundle['model_json'])
    rule=next(item for item in model['point_rules'] if item['premises']==[['topic','topic:3']])
    source_rows=prepare_source_rows(model,version=1)
    row=next(item for item in source_rows if item['subject']==rule['id'])
    def active(source, identifier, version=7):
        with psycopg.connect(service[2].dsn) as db:
            strength,confidence=db.execute('SELECT %s::real::double precision,%s::real::double precision',
                                           (source['stvStrength'],source['stvConfidence'])).fetchone()
        return {**source,'id':str(identifier),'namespace':'rules:global','ruleVersion':version,'ruleStatus':'active',
                'stvStrength':strength,'stvConfidence':confidence}
    row=active(row,123)
    retained=[active(item,125+index) for index,item in enumerate(mined['result']['retained_rule_rows'])]
    staged=[row,*retained]
    from recommendation.cli.prepare_mindplex_build import prepare
    reservation={'version':7,'activeRows':staged,
                 'sourceHash':source_facts_hash(staged,version=7,count=len(staged))}
    build=prepare(reservation,bundle,'build-http-1',120000)
    tampered=copy.deepcopy(build); tampered['runtime_bundle']['model_json'] += ' '
    assert call(service,'POST','/v1/recommendation/rule-library-builds',tampered,key=build['publication_id'])[0]==400
    assert call(service,'POST','/v1/recommendation/rule-library-builds',build,key=build['publication_id'])[0]==202
    built=wait_terminal(service,'/v1/recommendation/rule-library-builds/'+build['publication_id'])
    assert built['state']=='succeeded', built
    descriptor=built['descriptor']
    saved=service[3].get(owner='test-owner',artifact_id=descriptor['artifact_id'])
    assert saved and saved[0]==descriptor and len(saved[1]['point_rules'])==len(staged)
    from recommendation.integrations.rule_hash import scoring_input_hash
    from recommendation.tests.integration.test_scoring_contract import _request
    score, _ = _request()
    score['serializer_version'] = SERIALIZER
    score['scoring_policy_version'] = POLICY
    score['rule_library'] = {key:descriptor[key] for key in ('namespace','version','artifact_id','sha256')}
    score['hydration']['rules']['fact_count'] = len(staged)
    score['limits'] = {'execution_timeout_ms':15000, 'max_derivations':20000}
    score['input_hash'] = scoring_input_hash(score)
    connection=http.client.HTTPConnection('127.0.0.1',service[0],timeout=20)
    try:
        connection.request('POST','/v1/recommendation/score-slates',body=json.dumps(score),headers={
            'Authorization':'Bearer local-scoring-service-token-32-bytes-test',
            'Content-Type':'application/json','Idempotency-Key':score['score_run_id']})
        response=connection.getresponse()
        body=json.loads(response.read())
        assert response.status==200, body
        assert body['results'][0]['status']=='proved'
        assert body['results'][0]['fired_rule_ids']==[rule['id']]
    finally:
        connection.close()
    assert call(service,'POST','/v1/recommendation/rule-library-builds',build,key=build['publication_id'])==(200,built)
    other=next(item for item in model['point_rules'] if item['premises']==[['topic','topic:2']])
    second_row=next(item for item in source_rows if item['subject']==other['id'])
    second_row=active(second_row,124)
    competing_rows=[second_row,*retained]
    competing=copy.deepcopy(build); competing['publication_id']='build-conflict'
    competing['rule_rows']=competing_rows
    competing['rule_bindings']=[{'candidate_id':item['subject'],'source_fact_id':item['id'],'rule_id':item['subject']}
                                for item in competing_rows]
    competing['source_facts_hash']=source_facts_hash(competing_rows,version=7,count=len(competing_rows))
    assert call(service,'POST','/v1/recommendation/rule-library-builds',competing,key='build-conflict')[0]==202
    conflict=wait_terminal(service,'/v1/recommendation/rule-library-builds/build-conflict')
    assert conflict['state']=='failed' and conflict['error']['code']=='artifact_conflict'
    challenger_rows=[{**item,'ruleVersion':8} for item in competing_rows]
    challenger=copy.deepcopy(competing)
    challenger['publication_id']='build-challenger'
    challenger['rule_library']['version']=8
    challenger['rule_rows']=challenger_rows
    challenger['source_facts_hash']=source_facts_hash(challenger_rows,version=8,count=len(challenger_rows))
    assert call(service,'POST','/v1/recommendation/rule-library-builds',challenger,key='build-challenger')[0]==202
    challenger_result=wait_terminal(service,'/v1/recommendation/rule-library-builds/build-challenger')
    assert challenger_result['state']=='succeeded', challenger_result
    from recommendation.evaluation.heldout_slates import evaluate
    from recommendation.cli.evaluate_challenger import ScorerClient
    from recommendation.tests.integration.test_mindplex_facts import _fact
    evaluation_request=copy.deepcopy(score)
    evaluation_request['candidate_post_ids']=['1','2']
    evaluation_request['candidate_content_facts'].append(
        _fact('3','content','Inheritance','post:2',None,'topic:2',1,1))
    evaluation_request['hydration']['candidate_content']['fact_count']=2
    manifest={'schema_version':'mindplex-heldout-slates.v1','evaluation_id':'actual-petta-comparison',
        'training_frozen_at':'2026-12-06T00:00:00Z','evaluation_start':'2026-12-08T00:00:00Z',
        'evaluation_end':'2026-12-09T00:00:00Z','outcomes_settled_at':'2026-12-10T00:00:00Z',
        'outcome_policy_version':'certified-open.v1','negative_labels_certified':True,
        'slates':[{'impression_id':'actual-slate',
        'observed_at':'2026-12-08T12:00:00Z','snapshot_recorded_at':'2026-12-08T11:59:00Z',
        'request':evaluation_request,'outcomes':{'1':'opened','2':'not_opened'},
        'rule_hydration':{'incumbent':copy.deepcopy(score['hydration']['rules']),
                          'challenger':copy.deepcopy(score['hydration']['rules'])}}]}
    scorer=ScorerClient('http://127.0.0.1:'+str(service[0]),'local-scoring-service-token-32-bytes-test')
    comparison=evaluate(manifest,scorer.library(descriptor['artifact_id']),
        scorer.library(challenger_result['descriptor']['artifact_id']),scorer.score)
    assert comparison['auc_impressions']==1 and comparison['promotion_decision']=='not_made'
    assert 0 <= comparison['incumbent_macro_auc'] <= 1
    assert 0 <= comparison['challenger_macro_auc'] <= 1
    import os
    import subprocess
    import sys
    manifest_path=tmp_path/'heldout.json'; manifest_path.write_text(json.dumps(manifest))
    cli=subprocess.run([sys.executable,'-m','recommendation.cli.evaluate_challenger',
        '--manifest',str(manifest_path),'--scorer-url','http://127.0.0.1:'+str(service[0]),
        '--incumbent',descriptor['artifact_id'],'--challenger',challenger_result['descriptor']['artifact_id']],
        env={**os.environ,'SCORER_SERVICE_TOKEN':'local-scoring-service-token-32-bytes-test'},
        capture_output=True,text=True,timeout=30)
    assert cli.returncode==0, cli.stderr
    assert json.loads(cli.stdout)==comparison


def test_cancel_during_native_execution_fences_and_replays(service):
    req=mining_request(); req['mining_run_id']='cancel-running'
    assert call(service,'POST','/v1/recommendation/mining-jobs',req,key=req['mining_run_id'])[0]==202
    path='/v1/recommendation/mining-jobs/'+req['mining_run_id']
    deadline=time.monotonic()+10
    while time.monotonic()<deadline:
        state=call(service,'GET',path)[1]['state']
        if state=='running': break
        time.sleep(.05)
    assert state=='running'
    status, cancelled=call(service,'DELETE',path)
    assert status==200 and cancelled['state']=='cancelled'
    assert call(service,'GET',path)[1]==cancelled
    assert call(service,'POST','/v1/recommendation/mining-jobs',req,key=req['mining_run_id'])==(200,cancelled)


def test_control_service_boots_with_publication_settings(jobs, tmp_path):
    import hashlib
    import os
    import socket
    import subprocess
    import sys
    payload={}
    payload['model_sha256']=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),
        ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    template=tmp_path/'model.json'; template.write_text(json.dumps(payload))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
    env={**os.environ,'SCORER_DATABASE_URL':jobs.dsn,'SCORER_SERVICE_OWNER':'boot-owner',
         'SCORER_SERVICE_TOKEN':'boot-scoring-service-token-32-bytes-ok',
         'SCORER_DELETION_KEY_HEX':'11'*32,'SCORER_MINING_TEMPLATE':str(template),
         'SCORER_PUBLISH_TOKEN':'boot-publishing-service-token-32-bytes-ok',
         'SCORER_BUNDLE_SIGNING_KEY_HEX':'22'*32}
    process=subprocess.Popen([sys.executable,'-m','recommendation.cli.scoring_control','--port',str(port)],
        env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    try:
        client=(port,env['SCORER_PUBLISH_TOKEN'],jobs,None)
        for _ in range(100):
            try:
                status,result=call(client,'GET','/v1/recommendation/mining-jobs/missing')
                break
            except OSError:
                if process.poll() is not None:
                    raise AssertionError(process.stderr.read().decode())
                time.sleep(.1)
        else:
            raise AssertionError('control service did not start')
        assert status==404 and result['error']['code']=='not_found'
        assert call(client,'DELETE','/v1/recommendation/mining-jobs/blocked')[1]['state']=='cancelled'
    finally:
        process.terminate()
        try: process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait(timeout=5)
        process.stderr.close()
