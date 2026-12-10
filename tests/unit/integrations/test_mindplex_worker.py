import pytest
from types import SimpleNamespace
import json

from recommendation.cli import mindplex_worker as worker


def test_batch_preserves_order_and_isolates_failures(monkeypatch):
    class Scorer:
        def score(self, payload):
            if payload["userId"] == 2:
                raise RuntimeError("sensitive")
            return {"userId": payload["userId"]}
    monkeypatch.setattr(worker, "fetch_hydration", lambda _url, _token, user_id: {"userId": user_id})
    result = worker.score_users(Scorer(), "http://localhost", "token", [1, 2, 3])
    assert [item["userId"] for item in result] == [1, 2, 3]
    assert [item["error"] for item in result] == [None, "RuntimeError", None]
    assert "sensitive" not in str(result)


def test_refuses_other_user_hydration(monkeypatch):
    monkeypatch.setattr(worker, "fetch_hydration", lambda *_: {"userId": 2})
    result = worker.score_users(object(), "http://localhost", "token", [1])
    assert result[0]["result"] is None and result[0]["error"] == "ValueError"


@pytest.mark.parametrize("ids", [[], [1, 1], [True], [-1], list(range(1, 22))])
def test_rejects_invalid_batch(ids):
    with pytest.raises(ValueError):
        worker.score_users(object(), "http://localhost", "token", ids)


def test_backend_transport_requires_https_off_loopback():
    assert worker._backend_url("http://127.0.0.1:3000/") == "http://127.0.0.1:3000"
    assert worker._backend_url("https://backend.example") == "https://backend.example"
    with pytest.raises(ValueError):
        worker._backend_url("http://backend.example")
    with pytest.raises(ValueError):
        worker._backend_url("https://user:pass@backend.example")


def test_batch_pins_active_artifact_and_swaps_only_at_boundary(monkeypatch):
    first = {'namespace':'rules:global','version':1,'artifact_id':'a','sha256':'one','source_facts_hash':'x'}
    second = {**first, 'version':2, 'artifact_id':'b', 'sha256':'two'}
    active = [first]
    monkeypatch.setattr(worker, 'fetch_active_library', lambda *_: active[0])
    instances = []
    class Scorer:
        def __init__(self, model):
            self.lab = SimpleNamespace(version=model['source_rule_version'], _serving_model_sha256=model['model_sha256'])
            self.closed = False; instances.append(self)
        def score(self, payload): return {'snapshot':{}, 'userId':payload['userId']}
        def close(self): self.closed = True
    class Catalog:
        def get(self, *, owner, artifact_id):
            descriptor = first if artifact_id == 'a' else second
            return descriptor, {'source_rule_version':descriptor['version'], 'model_sha256':artifact_id}
    monkeypatch.setattr(worker, 'MindplexScorer', Scorer)
    scorer=worker.ActiveModelScorer(Catalog(),'owner','http://localhost','token')
    with scorer.pin() as pinned:
        assert pinned.score({'userId':1})['snapshot']['ruleLibrary']['artifact_id']=='a'
    with scorer.pin(): pass
    assert len(instances)==1
    active[0]=second
    with scorer.pin() as pinned:
        assert pinned.score({'userId':1})['snapshot']['ruleLibrary']['artifact_id']=='b'
    assert instances[0].closed and len(instances)==2
    with pytest.raises(RuntimeError,match='changed during batch'):
        with scorer.pin(): active[0]=first
    scorer.close()
    assert instances[1].closed


def test_missing_or_mismatched_artifact_never_falls_back(monkeypatch):
    descriptor={'artifact_id':'missing','version':1}
    monkeypatch.setattr(worker,'fetch_active_library',lambda *_:descriptor)
    catalog=SimpleNamespace(get=lambda **_:None)
    scorer=worker.ActiveModelScorer(catalog,'owner','http://localhost','token')
    with pytest.raises(ValueError,match='unavailable'):
        with scorer.pin(): pass


def test_backend_rule_rows_are_hash_checked(monkeypatch):
    from recommendation.integrations.rule_hash import source_facts_hash
    rows=[{'id':'1','namespace':'rules:global','linkType':'Implication','subject':'r',
           'predicate':None,'object':'rule','ruleStatus':'active','ruleVersion':1,
           'stvStrength':.8,'stvConfidence':.9,'source':'test'}]
    descriptor={'status':'ready','namespace':'rules:global','version':1,'rule_count':1,
                'source_facts_hash':source_facts_hash(rows,version=1,count=1)}
    class Response:
        def __enter__(self): return self
        def __exit__(self,*_): pass
        def read(self,_): return json.dumps({'data':{'descriptor':descriptor,'rows':rows}}).encode()
    monkeypatch.setattr(worker,'build_opener',lambda *_:SimpleNamespace(open=lambda *_args,**_kw:Response()))
    assert worker.fetch_active_library('http://localhost','token') == descriptor
    rows[0]['id']='2'
    with pytest.raises(ValueError,match='active rule response'):
        worker.fetch_active_library('http://localhost','token')
