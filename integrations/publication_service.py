"""Native workers and transactional dispatch for global mining and builds."""
from copy import deepcopy
import hashlib
import hmac
import json
import threading

import psycopg
import rfc8785

from .grounded_rank import validate_grounded_model
from .publication_jobs import JobBusy, JobConflict, JobLeaseLost
from .rule_artifacts import RuleArtifacts, _verify_model_digest
from .rule_hash import source_facts_hash
from .scoring_response import POLICY, SERIALIZER
from .scoring_worker import run_isolated, WorkerFailure, WorkerCleanupIncomplete
from .worker_recovery import local_process_scope, recover_local


def sign_bundle(bundle, key):
    result = deepcopy(bundle)
    result.pop('signature', None)
    result['signature'] = 'hmac-sha256:' + hmac.new(key, rfc8785.dumps(result), hashlib.sha256).hexdigest()
    return result


def verify_bundle(bundle, key, owner):
    if not isinstance(bundle, dict) or not isinstance(bundle.get('signature'), str):
        raise ValueError('invalid runtime bundle')
    expected = sign_bundle(bundle, key)['signature']
    if not hmac.compare_digest(bundle['signature'], expected):
        raise ValueError('runtime bundle signature mismatch')
    if bundle.get('owner_id') != owner:
        raise ValueError('runtime bundle belongs to a different owner')
    if bundle.get('schema_version') != 'recommendation-counted-bundle.v1':
        raise ValueError('unsupported runtime bundle')
    model = _bundle_model(bundle)
    _verify_model_digest(model)


def _bundle_model(bundle):
    from ..cli.scoring_control import _nonfinite, _object
    raw = bundle.get('model_json')
    if not isinstance(raw, str):
        raise ValueError('runtime bundle lacks model JSON')
    return json.loads(raw, object_pairs_hook=_object, parse_constant=_nonfinite)


def validate_build(request, key, owner):
    expected = {'contract_version','publication_id','source','rule_library','serializer_version',
                'scoring_policy_version','source_facts_hash','rule_rows','rule_bindings','runtime_bundle','limits'}
    if not isinstance(request, dict) or set(request) != expected or request['contract_version'] != 'mindplex-rule-publication.v1':
        raise ValueError('invalid build request')
    if request['serializer_version'] != SERIALIZER or request['scoring_policy_version'] != POLICY:
        raise ValueError('unsupported scoring policy')
    limits, library, source = request['limits'], request['rule_library'], request['source']
    if not isinstance(limits, dict) or set(limits) != {'max_duration_ms'} or type(limits['max_duration_ms']) is not int or not 1 <= limits['max_duration_ms'] <= 300000:
        raise ValueError('invalid build duration')
    if not isinstance(library, dict) or set(library) != {'namespace','version'} or library['namespace'] != 'rules:global':
        raise ValueError('invalid library')
    if not isinstance(source, dict) or set(source) != {'mining_run_id','dataset_id','dataset_sha256'}:
        raise ValueError('invalid build provenance')
    bundle = request['runtime_bundle']
    verify_bundle(bundle, key, owner)
    if (source['dataset_id'] != bundle.get('dataset_id') or source['dataset_sha256'] != bundle.get('dataset_sha256')
            or source['mining_run_id'] != bundle.get('mining_run_id')):
        raise ValueError('runtime bundle lineage mismatch')
    rows, bindings = request['rule_rows'], request['rule_bindings']
    digest = source_facts_hash(rows, version=library['version'], count=len(rows) if isinstance(rows,list) else 0)
    if digest != request['source_facts_hash'] or rows != sorted(rows,key=lambda row: int(row['id'])):
        raise ValueError('source row hash or ordering mismatch')
    if not isinstance(bindings,list) or len(bindings) != len(rows):
        raise ValueError('invalid rule bindings')
    rule_ids, candidates = set(), set()
    available = {rule['id'] for rule in _bundle_model(bundle)['point_rules']}
    for row,binding in zip(rows,bindings):
        if (not isinstance(binding,dict) or set(binding) != {'candidate_id','source_fact_id','rule_id'}
                or binding['source_fact_id'] != row['id'] or binding['rule_id'] != row['subject']
                or binding['candidate_id'] != binding['rule_id'] or binding['rule_id'] not in available
                or binding['rule_id'] in rule_ids or binding['candidate_id'] in candidates):
            raise ValueError('rule binding mismatch')
        rule_ids.add(binding['rule_id']); candidates.add(binding['candidate_id'])
    return request


def _select_model(model, bindings, version):
    _verify_model_digest(model)
    selected = {binding['rule_id'] for binding in bindings}
    model = deepcopy(model)
    retained = set(model.get('global_mining', {}).get('retained_rule_ids', []))
    if not retained <= selected:
        raise ValueError('retained history rules must be staged and bound')
    points, sources = model['point_rules'], model['compiled_point_rules']
    if len(points) != len(sources) or model['pair_rules']:
        raise ValueError('unsupported counted model')
    kept = [(rule, source) for rule, source in zip(points,sources) if rule['id'] in selected]
    if {rule['id'] for rule, _ in kept} != selected:
        raise ValueError('selected rules do not match bundle')
    channel_ids = {rule[name] for rule, _ in kept for name in ('point_variant_id','point_decision_id')}
    model['point_rules'] = [rule for rule, _ in kept]
    model['compiled_point_rules'] = [source for _, source in kept]
    model['compiled_point_channels'] = [source for source in model['compiled_point_channels']
        if any(source.startswith(f'(: {identifier} ') for identifier in channel_ids)]
    model['active_point_rule_ids'] = sorted(selected | channel_ids)
    model['source_rule_version'] = version
    model.pop('model_sha256',None)
    model['model_sha256'] = hashlib.sha256(json.dumps(model,sort_keys=True,separators=(',',':'),
        ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    validate_grounded_model(model)
    return model


def mining_worker(payload):
    from ..cli.mine_counted import _worker
    result = _worker(payload['request'],payload['context']['template'],1)['result']
    bundle = result['runtime_bundle']
    if bundle is not None:
        # Canonical JSON changes 0.0 to 0; preserve the native model's exact
        # numeric spelling inside the signed bundle so its digest survives.
        bundle['model_json'] = json.dumps(bundle.pop('model'), sort_keys=True,
                                         separators=(',',':'), ensure_ascii=False, allow_nan=False)
    return result


def build_worker(payload):
    request, key = payload['request'], bytes.fromhex(payload['key'])
    validate_build(request,key,payload['owner'])
    model = _select_model(_bundle_model(request['runtime_bundle']),request['rule_bindings'],request['rule_library']['version'])
    source = request['source']
    # Job IDs are excluded from artifact content identity.
    provenance = {'dataset_id':source['dataset_id'], 'dataset_sha256':source['dataset_sha256']}
    descriptor,package = RuleArtifacts.prepare(rows=request['rule_rows'],version=request['rule_library']['version'],
        model=model,serializer_version=request['serializer_version'],scoring_policy_version=request['scoring_policy_version'],
        provenance=provenance,bindings=request['rule_bindings'])
    return {'descriptor':descriptor,'package_json':json.dumps(package,sort_keys=True,
        separators=(',',':'),ensure_ascii=False,allow_nan=False)}


class JobDispatcher:
    def __init__(self, jobs, *, owner, signing_key, memory_mb=4096):
        if not isinstance(signing_key,bytes) or len(signing_key)<32:
            raise ValueError('a shared bundle signing key of at least 32 bytes is required')
        if type(memory_mb) is not int or not 512 <= memory_mb <= 16384:
            raise ValueError('invalid per-process address-space limit')
        self.jobs,self.owner,self.key,self.memory_mb = jobs,owner,signing_key,memory_mb
        self.stop_event=threading.Event(); self.thread=None
        self.threads=set(); self.threads_lock=threading.Lock()
        self.local = {kind:threading.BoundedSemaphore(1) for kind in ('mining','build')}

    def start(self):
        if self.thread is not None:
            raise RuntimeError('dispatcher already started')
        self.thread=threading.Thread(target=self._loop,daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3)
        with self.threads_lock:
            active = list(self.threads)
        for thread in active:
            thread.join(timeout=5)

    def _loop(self):
        while not self.stop_event.is_set():
            try:
                recover_local(self.jobs,owner=self.owner)
                pending=self.jobs.pending(owner=self.owner)
                for owner,kind,job_id in pending:
                    if owner != self.owner or not self.local[kind].acquire(blocking=False):
                        continue
                    thread=threading.Thread(target=self._run, args=(owner,kind,job_id), daemon=True)
                    with self.threads_lock:
                        self.threads.add(thread)
                    thread.start()
            except (psycopg.Error,RuntimeError):
                pass
            self.stop_event.wait(.5)

    def _run(self,owner,kind,job_id):
        attempt=None
        try:
            claim=self.jobs.claim(owner=owner,kind=kind,job_id=job_id)
            if not claim:
                return
            attempt=claim['attempt']
            remaining=int(claim['remaining_ms'])
            if remaining<1:
                raise TimeoutError('job deadline expired')
            def active():
                if self.stop_event.is_set():
                    raise JobLeaseLost('dispatcher stopped')
                self.jobs.renew(owner=owner,kind=kind,job_id=job_id,attempt=attempt)
            context=claim['context']
            # Queued jobs accepted before the memory policy retain their template.
            if kind == 'mining' and isinstance(context,dict) and 'model_sha256' in context:
                context={'template':context, 'memory_mb':self.memory_mb}
            if context is None:
                context={'memory_mb':self.memory_mb}
            memory_mb=context.get('memory_mb')
            if type(memory_mb) is not int or not 512 <= memory_mb <= 16384:
                raise ValueError('invalid frozen worker memory policy')
            payload={'request':claim['request'],'context':context}
            function=mining_worker
            if kind=='build':
                payload['key']=self.key.hex(); payload['owner']=owner; function=build_worker
            scope=local_process_scope()
            def record(group):
                if scope is not None:
                    self.jobs.register_worker(owner=owner,kind=kind,job_id=job_id,attempt=attempt,
                                              process_group=group,process_scope=scope)
                active()
            result=run_isolated(function,payload,timeout_ms=min(remaining,300000),
                                max_timeout_ms=300000,ensure_active=active,on_ready=record,
                                address_space_bytes=memory_mb * 1024 * 1024)
            if kind=='mining':
                if result['runtime_bundle'] is not None:
                    result['runtime_bundle']['mining_run_id']=job_id
                    result['runtime_bundle']['owner_id']=owner
                    result['runtime_bundle']=sign_bundle(result['runtime_bundle'],self.key)
                self.jobs.finish(owner=owner,kind=kind,job_id=job_id,attempt=attempt,result=result)
            else:
                def publish(db, value):
                    RuleArtifacts.insert_prepared(db,owner=owner,descriptor=value['descriptor'],
                                                  package=json.loads(value['package_json']),enforce_version=True)
                    return value['descriptor']
                self.jobs.finish(owner=owner,kind=kind,job_id=job_id,attempt=attempt,result=result,publish=publish)
        except JobBusy:
            pass
        except WorkerCleanupIncomplete:
            # Keep the worker registered. Capacity remains quarantined until an
            # operator confirms that the entire process group has stopped.
            attempt=None
        except (JobLeaseLost,psycopg.Error):
            pass
        except (WorkerFailure,ValueError,TimeoutError,RuntimeError) as error:
            if attempt is not None:
                code = ('reasoning_timeout' if isinstance(error,TimeoutError) else
                        'artifact_conflict' if str(error)=='artifact_conflict' else 'reasoning_failed')
                try:
                    self.jobs.finish(owner=owner,kind=kind,job_id=job_id,attempt=attempt,
                        error={'code':code,'message':'Job did not complete','retryable':False})
                    attempt=None
                except (JobLeaseLost,psycopg.Error):
                    pass
        finally:
            if attempt is not None:
                try:
                    self.jobs.retire(owner=owner,kind=kind,job_id=job_id,attempt=attempt)
                except (JobLeaseLost,psycopg.Error):
                    pass
            self.local[kind].release()
            with self.threads_lock:
                self.threads.discard(threading.current_thread())
