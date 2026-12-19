"""Mine a provisional counted dataset locally in a deadline-bounded worker.

This command is not the durable multi-replica HTTP mining job API.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from ..integrations.counted_mining import build_model, mine_counted, validate_request
from ..integrations.grounded_rank import validate_grounded_model
from ..integrations.rule_artifacts import _validate_native_model, prepare_source_rows


MAX_BYTES = 2 * 1024 * 1024


def _read(path, limit):
    path = Path(path)
    if path.stat().st_size > limit:
        raise ValueError('input exceeds size limit')
    from .scoring_control import _nonfinite, _object
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_object, parse_constant=_nonfinite)


def _worker(request, template, version):
    from petta import PeTTa
    from ..paths import MINER_DIR
    petta = PeTTa()
    for filename in ('helpers.metta', 'fpMiner.metta', 'countedCalibration.metta'):
        petta.load_metta_file(str(MINER_DIR / filename))
    result = mine_counted(petta, request)
    bundle = None
    retained_rows = []
    if result['candidate_rules']:
        model = build_model(result, template, version=version)
        validate_grounded_model(model)
        rows = prepare_source_rows(model, version=version)
        retained = set(model['global_mining']['retained_rule_ids'])
        retained_rows = [{**row, 'source': 'recommendation-template@v1'}
                         for row in rows if row['subject'] in retained]
        _validate_native_model(model)
        bundle = {'schema_version': 'recommendation-counted-bundle.v1',
                  'dataset_id': request['dataset']['dataset_id'],
                  'dataset_sha256': request['dataset_sha256'],
                  'mining_profile_version': request['mining_profile_version'],
                  'calibration_parameters': result['calibration_parameters'], 'model': model}
    return {'contract_version': request['contract_version'], 'mining_run_id': request['mining_run_id'],
            'mining_profile_version': request['mining_profile_version'],
            'dataset_id': request['dataset']['dataset_id'], 'dataset_sha256': request['dataset_sha256'],
            'state': 'succeeded', 'result': {**result, 'retained_rule_rows': retained_rows,
                                              'runtime_bundle': bundle}, 'error': None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--template', required=True, help='validated existing serving-model JSON')
    parser.add_argument('--version', type=int, required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker:
            from .scoring_control import _nonfinite, _object
            snapshot = json.loads(sys.stdin.buffer.read(), object_pairs_hook=_object, parse_constant=_nonfinite)
            request, template = snapshot['request'], snapshot['template']
        else:
            request, template = _read(args.request, MAX_BYTES), _read(args.template, 16 * 1024 * 1024)
        validate_request(request)
        if not 1 <= args.version <= 2147483647:
            raise ValueError('invalid version')
        if args.worker:
            payload = _worker(request, template, args.version)
            text = json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
            if len(text.encode('utf-8')) > MAX_BYTES:
                raise ValueError('result exceeds size limit')
            print(text)
            return
        env = {**os.environ, 'RECOMMENDATION_DISABLE_DEFAULT_LAB': '1'}
        command = [sys.executable, '-m', 'recommendation.cli.mine_counted', '--worker',
                   '--request', args.request, '--template', args.template, '--version', str(args.version)]
        snapshot = json.dumps({'request': request, 'template': template}, ensure_ascii=False, allow_nan=False).encode()
        worker = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  start_new_session=True)
        try:
            output, error = worker.communicate(input=snapshot, timeout=request['limits']['max_duration_ms'] / 1000)
        except subprocess.TimeoutExpired:
            os.killpg(worker.pid, signal.SIGKILL)
            worker.communicate()
            raise TimeoutError('mining deadline expired') from None
        if worker.returncode:
            raise RuntimeError('mining worker failed: ' + error.decode('utf-8', 'replace')[-2000:])
        sys.stdout.buffer.write(output)
    except (ValueError, OSError, RuntimeError, TimeoutError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == '__main__':
    main()
