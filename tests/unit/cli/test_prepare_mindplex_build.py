from copy import deepcopy

import pytest

from recommendation.cli.prepare_mindplex_build import prepare
from recommendation.integrations.rule_hash import source_facts_hash


def test_reserved_rows_are_bound_to_build_and_tampering_is_rejected():
    rows = [{'id':'1','namespace':'rules:global','linkType':'Implication','subject':'r',
             'predicate':None,'object':'rule','ruleStatus':'active','ruleVersion':2,
             'stvStrength':.8,'stvConfidence':.9,'source':'test'}]
    reservation = {'version':2,'activeRows':rows,'sourceHash':source_facts_hash(rows,version=2,count=1)}
    bundle = {'mining_run_id':'run','dataset_id':'dataset','dataset_sha256':'sha256:' + 'a'*64}
    result = prepare(reservation,bundle,'build',1000)
    assert result['rule_rows'] == rows
    assert result['rule_bindings'] == [{'candidate_id':'r','source_fact_id':'1','rule_id':'r'}]
    changed = deepcopy(reservation); changed['activeRows'][0]['id'] = '2'
    with pytest.raises(ValueError,match='source hash'):
        prepare(changed,bundle,'build',1000)
