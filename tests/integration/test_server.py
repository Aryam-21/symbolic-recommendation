import unittest
import copy 
import threading

from unittest import mock
from recommendation.app.server import Lab, fixture
from recommendation.mining.rule_parser import balanced_forms


class ChampionServerTest(unittest.TestCase):
    def setUp(self):
        self.lab=Lab(data=fixture(),config={
            "min_support":2,
            "pair_min_support":2,
            "max_rules":8,
            "pair_max_rules":8,
        })
        self.addCleanup(self.lab.close)
    
    def test_failure_inside_promotion_keeps_live_state(self):
        def state():
            return (self.lab.version,self.lab.engine.pid,
                    self.lab.last_mined_at,
                    self.lab._last_mined_event_sequence)
        before=state()
        # First call is the staged build, second is promotion.
        with mock.patch.object(
            self.lab,"_retained_live_relational_proofs",
            side_effect=[{},RuntimeError("forced failure")],
        ):
            with self.assertRaisesRegex(RuntimeError,"forced failure"):
                self.lab.mine()
        self.assertEqual(state(),before)

    def test_real_fpminer_rules_are_compiled_into_petta(self):
        self.assertTrue(self.lab.mined_rules)
        self.assertTrue(balanced_forms(" ".join(self.lab.mined_output)))
        self.assertTrue(all(
            rule["source"].endswith("miner/fpMiner.metta")
            for rule in self.lab.mined_rules
        ))
        self.assertIsNotNone(self.lab.engine.pid)
        self.assertFalse(any(
            predicate=="pair_recent_empirical_ctr"
            for rule in self.lab.pair_rules for predicate,_value in rule["premises"]
        ))

    def test_promotion_retires_the_old_engine(self):
        old_engine=self.lab.engine
        self.lab.mine()
        self.assertIsNot(self.lab.engine,old_engine)
        self.assertIsNone(old_engine.pid)
        self.assertIsNotNone(self.lab.engine.pid)

    def test_readers_wait_for_promotion_to_finish(self):
        swapped,release=threading.Event(),threading.Event()
        prune=self.lab._prune_mining_workspace_cache
        def pause():
            # Engine is swapped here, but caches are not yet cleared.
            swapped.set()
            release.wait(60)
            return prune()
        results={}
        def run(name,call):
            try: results[name]=call()
            except BaseException as error: results[name]=error
        def start(name,call):
            thread=threading.Thread(target=run,args=(name,call))
            thread.start()
            return thread

        with mock.patch.object(
            self.lab,"_prune_mining_workspace_cache",side_effect=pause
        ):
            threads=[start("mine",self.lab.mine)]
            try:
                self.assertTrue(swapped.wait(60))
                readers=[start("score",lambda:self.lab.score("u1")),
                         start("feed",lambda:self.lab.feed_page("u1"))]
                threads+=readers
                for reader in readers:
                    reader.join(5)
                    self.assertTrue(reader.is_alive())
            finally:
                release.set()
                for thread in threads: thread.join(60)

        self.assertEqual(set(results),{"mine","score","feed"})
        for result in results.values():
            self.assertNotIsInstance(result,BaseException)

    def _ranking(self):
        rows=self.lab.score("u1",cache_result=False)
        return [row["article"]["id"] for row in rows]

    def test_failed_mine_keeps_previous_serving_state(self):
        for stage in ("_mine_pairwise","_prewarm_serving_channels",
                      "_promote_background_mining"):
            with self.subTest(stage=stage):
                rules=copy.deepcopy(self.lab.mined_rules)
                pair_rules=copy.deepcopy(self.lab.pair_rules)
                version=self.lab.version
                pid=self.lab.engine.pid
                ranking=self._ranking()
                templates=dict(self.lab._point_channel_templates)

                with mock.patch.object(
                    self.lab,stage,
                    side_effect=RuntimeError("forced failure"),
                ):
                    with self.assertRaisesRegex(RuntimeError,"forced failure"):
                        self.lab.mine()

                self.assertEqual(self.lab.mined_rules,rules)
                self.assertEqual(self.lab.pair_rules,pair_rules)
                self.assertEqual(self.lab.version,version)
                self.assertEqual(self.lab.engine.pid,pid)
                self.assertEqual(self.lab._point_channel_templates,templates)
                self.assertEqual(self._ranking(),ranking)

    def test_successful_mine_promotes_new_serving_state(self):
        version=self.lab.version
        pid=self.lab.engine.pid

        result=self.lab.mine()

        self.assertEqual(result["execution"],"synchronous")
        self.assertEqual(self.lab.version,version+1)
        self.assertNotEqual(self.lab.engine.pid,pid)
        self.assertTrue(self._ranking())
        rules=self.lab.mined_rules
        version=self.lab.version
        pid=self.lab.engine.pid
        templates=dict(self.lab._point_channel_templates)

        with mock.patch.object(
            self.lab,"_prewarm_serving_channels",
            side_effect=RuntimeError("forced failure"),
        ):
            with self.assertRaisesRegex(RuntimeError,"forced failure"):
                self.lab.mine()

        self.assertEqual(self.lab.mined_rules,rules)
        self.assertEqual(self.lab.version,version)
        self.assertEqual(self.lab.engine.pid,pid)
        self.assertEqual(self.lab._point_channel_templates,templates)
    def test_architecture_is_fixed_but_bounded_parameters_are_configurable(self):
        configured=self.lab.configure({"min_support":3,"top_k":4})
        self.assertEqual(configured["min_support"],3)
        self.assertEqual(configured["top_k"],4)
        with self.assertRaisesRegex(ValueError,"fixed to"):
            self.lab.configure({"ranking_mode":"pointwise"})
        with self.assertRaisesRegex(ValueError,"fixed to"):
            self.lab.configure({"miner_strategy":"fixed_combinations"})
        configured=self.lab.configure({
            "pair_feature_profile":"llm_conditional_quantile_causal_popularity"
        })
        self.assertEqual(
            configured["pair_feature_profile"],
            "llm_conditional_quantile_causal_popularity",
        )
        with self.assertRaisesRegex(ValueError,"must be one of"):
            self.lab.configure({"pair_feature_profile":"unknown"})

    def test_benchmark_runs_the_champion_path(self):
        result=self.lab.benchmark({
            "remine":False,
            "eval_case_limit":2,
            "max_candidates":0,
        })
        self.assertEqual(result["cases"],2)
        self.assertIsNotNone(result["auc"])
        self.assertEqual(
            result["config"]["miner_strategy"],"petta_conditional_seed_only"
        )
        self.assertEqual(
            result["config"]["pair_feature_profile"],
            "llm_conditional_quantile_causal_popularity",
        )

    def test_momentum_is_mined_and_proved_when_observed(self):
        data=fixture()
        # Controlled test observations make the intended pattern identifiable.
        for event in data["events"]:
            event["recent_empirical_ctr"]=0.8 if event["action"]=="click" else 0.1
        lab=Lab(data=data,config={"min_support":2,"pair_min_support":2,
                                  "max_rules":8,"pair_max_rules":8})
        self.addCleanup(lab.close)
        rules=[r for r in lab.pair_rules
               if ("pair_recent_empirical_ctr","left") in r["premises"]]
        self.assertTrue(rules)
        lab.score("u1",candidates=["n1","n4"],contexts={
            "n1":{"recent_empirical_ctr":0.8},
            "n4":{"recent_empirical_ctr":0.1},
        })
        dependencies={r.get("dependency_id",r["id"]) for r in rules}
        self.assertTrue(dependencies & set(lab._pair_proof_origins.values()))

    def test_feedback_updates_and_reranks_the_same_session(self):
        page=self.lab.feed_page("u1",limit=3)
        selected=page["feed"][0]
        result=self.lab.event(
            "u1",selected["article"]["id"],"skip",
            context=selected.get("context"),
            impression=selected.get("impression"),
            feed_session=page["session"],
            queue_revision=page["queue_revision"],
            feed_position=page["position"],
        )
        self.assertTrue(result["profile_changed"])
        self.assertEqual(
            result["queue_revision"]["session"],page["session"]
        )
        self.assertGreaterEqual(
            result["queue_revision"]["reranked_candidates"],1
        )

    def test_external_candidate_slate_is_proof_ranked(self):
        result=self.lab.rerank("u1",["n1","n2","n3"],limit=2)
        self.assertEqual(result["engine"],"PeTTaChainer")
        self.assertEqual(result["candidate_count"],3)
        self.assertEqual(result["result_count"],2)
        self.assertEqual(len(result["recommendations"]),2)
        self.assertTrue(all(row["engine"]=="PeTTaChainer"
                            for row in result["recommendations"]))

    def test_external_candidate_slate_is_bounded_and_unambiguous(self):
        with self.assertRaisesRegex(ValueError,"duplicates"):
            self.lab.rerank("u1",["n1","n1"],limit=1)
        with self.assertRaisesRegex(ValueError,"outside the slate"):
            self.lab.rerank(
                "u1",["n1"],contexts={"n2":{"topic":"technology"}},
                limit=1,
            )
        self.lab.configure({"rerank_candidate_limit":2})
        with self.assertRaisesRegex(ValueError,"rerank_candidate_limit=2"):
            self.lab.rerank("u1",["n1","n2","n3"],limit=1)


if __name__ == "__main__":
    unittest.main()
