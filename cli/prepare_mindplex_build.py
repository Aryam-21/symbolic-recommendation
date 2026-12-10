"""Turn a backend ID reservation and signed mining bundle into a build request."""
import argparse
import json
from pathlib import Path

from ..integrations.rule_hash import source_facts_hash
from ..integrations.scoring_response import POLICY, SERIALIZER
from .scoring_control import _nonfinite, _object


def prepare(reservation, bundle, publication_id, max_duration_ms):
    if not isinstance(reservation, dict) or not isinstance(bundle, dict):
        raise ValueError('invalid reservation or bundle')
    version, rows = reservation.get('version'), reservation.get('activeRows')
    if not isinstance(rows, list) or source_facts_hash(rows, version=version, count=len(rows)) != reservation.get('sourceHash'):
        raise ValueError('reserved rows do not match source hash')
    if rows != sorted(rows, key=lambda row: int(row['id'])) or len({row['subject'] for row in rows}) != len(rows):
        raise ValueError('reserved rows must have unique rule IDs in fact-ID order')
    if not isinstance(publication_id, str) or not publication_id or type(max_duration_ms) is not int or not 1 <= max_duration_ms <= 300000:
        raise ValueError('invalid publication identity or duration')
    source = {key: bundle.get(key) for key in ('mining_run_id', 'dataset_id', 'dataset_sha256')}
    if any(not isinstance(value, str) or not value for value in source.values()):
        raise ValueError('signed bundle lacks mining lineage')
    return {'contract_version':'mindplex-rule-publication.v1', 'publication_id':publication_id,
        'source':source, 'rule_library':{'namespace':'rules:global','version':version},
        'serializer_version':SERIALIZER, 'scoring_policy_version':POLICY,
        'source_facts_hash':reservation['sourceHash'], 'rule_rows':rows,
        'rule_bindings':[{'candidate_id':row['subject'],'source_fact_id':row['id'],'rule_id':row['subject']} for row in rows],
        'runtime_bundle':bundle, 'limits':{'max_duration_ms':max_duration_ms}}


def _read(path):
    path = Path(path)
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError('input exceeds size limit')
    return json.loads(path.read_text(encoding='utf8'), object_pairs_hook=_object, parse_constant=_nonfinite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reservation', required=True)
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--publication-id', required=True)
    parser.add_argument('--max-duration-ms', type=int, default=120000)
    args = parser.parse_args()
    print(json.dumps(prepare(_read(args.reservation), _read(args.bundle), args.publication_id, args.max_duration_ms),
                     sort_keys=True, separators=(',', ':'), allow_nan=False))


if __name__ == '__main__':
    main()
