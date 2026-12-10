"""Compare pinned scorer artifacts on a frozen chronological slate manifest."""
import argparse
import http.client
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

from ..evaluation.heldout_slates import evaluate
from .scoring_control import _nonfinite, _object


class ScorerClient:
    def __init__(self, origin, token):
        parsed = urlsplit(origin)
        if (parsed.username or parsed.password or parsed.path not in ('', '/') or parsed.query or parsed.fragment
                or parsed.scheme not in ('http','https') or not parsed.hostname
                or (parsed.scheme == 'http' and parsed.hostname not in ('localhost','127.0.0.1','::1'))):
            raise ValueError('scorer origin must be HTTPS or loopback HTTP')
        if not isinstance(token,str) or len(token.encode()) < 32 or any(char in token for char in '\r\n'):
            raise ValueError('SCORER_SERVICE_TOKEN must be configured')
        self.origin,self.token=parsed,token

    def _call(self, method, path, body=None, run_id=None):
        connection_type=http.client.HTTPSConnection if self.origin.scheme=='https' else http.client.HTTPConnection
        connection=connection_type(self.origin.hostname,self.origin.port,timeout=25)
        headers={'Authorization':'Bearer '+self.token,'Content-Type':'application/json'}
        if run_id is not None:
            headers['Idempotency-Key']=run_id
        try:
            connection.request(method,path,body=json.dumps(body,ensure_ascii=False,allow_nan=False) if body is not None else None,
                               headers=headers)
            response=connection.getresponse()
            if response.status!=200 or response.getheader('Content-Type','').split(';',1)[0].strip().lower()!='application/json':
                response.read(4096)
                raise RuntimeError(f'scorer returned HTTP {response.status}')
            raw=response.read(2*1024*1024+1)
            if len(raw)>2*1024*1024:
                raise ValueError('scorer response exceeds size limit')
            return json.loads(raw,object_pairs_hook=_object,parse_constant=_nonfinite)
        finally:
            connection.close()

    def library(self, artifact_id):
        import re
        if not isinstance(artifact_id,str) or not re.fullmatch(r'sha256-[0-9a-f]{64}',artifact_id):
            raise ValueError('invalid artifact id')
        descriptor=self._call('GET','/v1/recommendation/rule-libraries/'+artifact_id)
        if not isinstance(descriptor,dict) or descriptor.get('artifact_id')!=artifact_id or descriptor.get('status')!='ready':
            raise ValueError('invalid library descriptor')
        return descriptor

    def score(self, request, descriptor):
        return self._call('POST','/v1/recommendation/score-slates',request,request['score_run_id'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--scorer-url',required=True)
    parser.add_argument('--incumbent',required=True)
    parser.add_argument('--challenger',required=True)
    parser.add_argument('--promotion-policy',help='Predeclared JSON review policy; never activates a rule library')
    args=parser.parse_args()
    try:
        path=Path(args.manifest)
        if path.stat().st_size>16*1024*1024:
            raise ValueError('manifest exceeds size limit')
        manifest=json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=_object,parse_constant=_nonfinite)
        client=ScorerClient(args.scorer_url,os.environ.get('SCORER_SERVICE_TOKEN',''))
        policy = None
        if args.promotion_policy:
            policy_path = Path(args.promotion_policy)
            if policy_path.stat().st_size > 16384:
                raise ValueError('promotion policy exceeds size limit')
            policy = json.loads(policy_path.read_text(encoding='utf-8'),object_pairs_hook=_object,parse_constant=_nonfinite)
        result=evaluate(manifest,client.library(args.incumbent),client.library(args.challenger),client.score,
                        promotion_policy=policy)
        print(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False))
    except (ValueError,KeyError,RuntimeError,OSError) as error:
        print(str(error),file=sys.stderr)
        raise SystemExit(1) from error


if __name__=='__main__':
    main()
