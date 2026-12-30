import copy
import inspect
import signal
import sys
import threading
import types
import unittest
from unittest import mock

from recommendation.app.server import BACKGROUND_MODEL_FIELDS, Lab, fixture
from recommendation.mining.rule_parser import balanced_forms


class _ObservedLock:
    """Delegate to a Lab lock and report which named threads ask for it."""

    def __init__(self,lock,names):
        self.lock=lock
        self.attempted={name:threading.Event() for name in names}

    def __enter__(self):
        event=self.attempted.get(threading.current_thread().name)
        if event is not None: event.set()
        self.lock.acquire()
        return self

    def __exit__(self,*_exc):
        self.lock.release()


class _FakeEngine:
    def __init__(self):
        self.pid=1

    def close(self):
        self.pid=None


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
        retained=self.lab._retained_live_relational_proofs
        entered=[]
        def fail_in_promotion(*ledger):
            # Only promotion passes the staged ledger.
            if not ledger: return retained()
            entered.append(True)
            raise RuntimeError("forced failure")
        with mock.patch.object(
            self.lab,"_retained_live_relational_proofs",
            side_effect=fail_in_promotion,
        ):
            with self.assertRaisesRegex(RuntimeError,"forced failure"):
                self.lab.mine()
        self.assertEqual(entered,[True])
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

    def test_interrupted_cleanup_after_swap_leaves_one_version(self):
        old_engine=self.lab.engine
        version=self.lab.version
        with mock.patch.object(
            self.lab,"_prune_mining_workspace_cache",
            side_effect=KeyboardInterrupt,
        ):
            with self.assertRaises(KeyboardInterrupt):
                self.lab.mine()
        self.assertEqual(self.lab.version,version+1)
        self.assertEqual(self.lab.last_mining["version"],version+1)
        self.assertIsNot(self.lab.engine,old_engine)
        self.assertIsNone(old_engine.pid)
        self.assertTrue(self._ranking())

    def _promotion_harness(self):
        """Run promotion on stand-ins, calling on_line before each traced line."""
        lab=self.lab
        promote=inspect.unwrap(type(lab)._promote_background_mining)
        fields=("version","config","last_mining","_live_relational_proof_ledger",
                "_loaded_point_channels","_point_channel_proof_cache",
                "_point_channel_templates","_loaded_pair_channels",
                "_pair_channel_proof_cache","_pair_channel_templates",
                "_pair_calibration_cache")
        original=dict(lab.__dict__)

        def restore():
            lab.__dict__.clear()
            lab.__dict__.update(original)
        self.addCleanup(restore)

        def attempt(on_line=lambda count,line: None):
            restore()
            old,new=_FakeEngine(),_FakeEngine()
            lab.engine=old
            lab.lock=threading.RLock()
            lab._prune_mining_workspace_cache=lambda: {}
            staged=types.SimpleNamespace(
                **{field:object() for field in (*BACKGROUND_MODEL_FIELDS,*fields)}
            )
            staged.engine,staged.config=new,lab.config
            staged.version,staged.last_mining=lab.version+1,{}
            staged._live_relational_proof_ledger={}
            snapshot=types.SimpleNamespace(
                base_version=lab.version,event_sequence=lab._event_sequence
            )
            before=dict(lab.__dict__)
            lines=[]
            def trace(frame,event,_arg):
                if frame.f_code is not promote.__code__: return None
                if event=="line":
                    lines.append(frame.f_lineno)
                    on_line(len(lines),frame.f_lineno)
                return trace
            interrupted=False
            previous=sys.gettrace()
            sys.settrace(trace)
            try:
                lab._promote_background_mining(snapshot,staged)
            except KeyboardInterrupt:
                interrupted=True
            finally:
                sys.settrace(previous)
            changed={key for key,value in lab.__dict__.items()
                     if key not in before or before[key] is not value}
            return types.SimpleNamespace(
                lines=len(lines),changed=changed,old=old,new=new,
                staged=staged,interrupted=interrupted,
            )
        return promote,attempt

    def test_error_at_any_promotion_line_never_mixes_state(self):
        """Raise at each line of promotion; state must be all old or all new."""
        promote,attempt=self._promotion_harness()
        source,first=inspect.getsourcelines(promote)
        # Signals raised during cleanup are covered by the next test.
        cleanup=first+next(
            index for index,line in enumerate(source)
            if line.strip()=="finally:"
        )
        clean=attempt()
        self.assertIn("version",clean.changed)
        for stop_at in range(1,clean.lines+1):
            def fail(count,line):
                if count==stop_at and line<cleanup: raise KeyboardInterrupt
            with self.subTest(line=stop_at):
                run=attempt(fail)
                if self.lab.engine is run.old:
                    self.assertEqual(run.changed,set())
                    self.assertIsNotNone(run.old.pid)
                    self.assertIs(run.staged.engine,run.new)
                else:
                    self.assertIs(self.lab.engine,run.new)
                    self.assertEqual(run.changed,clean.changed)
                    self.assertIsNone(run.old.pid)
                    self.assertIsNone(run.staged.engine)

    def test_repeated_ctrl_c_waits_for_promotion_and_cleanup(self):
        """Send two real signals from each line, including the cleanup lines."""
        _,attempt=self._promotion_harness()
        handler=signal.getsignal(signal.SIGINT)
        clean=attempt()
        for first_at in range(1,clean.lines+1):
            def interrupt(count,_line):
                if count in (first_at,first_at+1):
                    signal.raise_signal(signal.SIGINT)
            with self.subTest(line=first_at):
                run=attempt(interrupt)
                self.assertTrue(run.interrupted)
                self.assertIs(self.lab.engine,run.new)
                self.assertEqual(run.changed,clean.changed)
                self.assertIsNone(run.old.pid)
                self.assertIsNotNone(run.new.pid)
                self.assertIsNone(run.staged.engine)
                self.assertIs(signal.getsignal(signal.SIGINT),handler)

    def test_first_score_after_mine_reuses_warmed_channels(self):
        self.lab.mine()
        self.assertTrue(self.lab._point_channel_proof_cache)
        engine=self.lab.engine
        with mock.patch.object(
            engine,"query_many",wraps=engine.query_many
        ) as query:
            self.assertTrue(self._ranking())
        queries=[atom for call in query.call_args_list for atom in call.args[0]]
        self.assertFalse(
            [atom for atom in queries
             if "(PointSignal " in atom or "(PairSignal " in atom]
        )

    def _pause_mine(self,target,name,should_pause=lambda args: True):
        """Run mine() in a thread and hold it inside one of its own calls."""
        paused,release=threading.Event(),threading.Event()
        original=getattr(target,name)
        results={}
        def pause(*args,**kwargs):
            result=original(*args,**kwargs)
            if (threading.current_thread().name=="mine"
                    and not paused.is_set() and should_pause(args)):
                paused.set()
                release.wait(120)
            return result
        def run():
            try: results["mine"]=self.lab.mine()
            except BaseException as error: results["mine"]=error
        patcher=mock.patch.object(target,name,side_effect=pause)
        patcher.start()
        self.addCleanup(patcher.stop)
        thread=threading.Thread(target=run,name="mine")
        thread.start()
        self.addCleanup(thread.join,120)
        self.addCleanup(release.set)
        self.assertTrue(paused.wait(120),f"mine did not pause: {results}")
        return thread,release,results

    def test_feedback_during_capture_stays_pending(self):
        users=self.lab.data["users"]
        miner,release,results=self._pause_mine(
            copy,"deepcopy",lambda args: args[0] is users
        )
        lock=_ObservedLock(self.lab.lock,("feedback",))
        with mock.patch.object(self.lab,"lock",lock):
            feedback=threading.Thread(
                target=self.lab.event,args=("u1","n1","skip"),name="feedback"
            )
            feedback.start()
            # Fixed code blocks on the lock; unlocked code just finishes.
            while feedback.is_alive() and not lock.attempted["feedback"].wait(0.05):
                pass
            release.set()
            miner.join(120); feedback.join(120)
        self.assertNotIsInstance(results["mine"],BaseException)
        self.assertEqual(self.lab.pending_events,1)
        self.assertEqual(
            self.lab._event_sequence,self.lab._last_mined_event_sequence+1
        )

    def test_readers_wait_for_promotion_to_finish(self):
        miner,release,results=self._pause_mine(
            self.lab,"_prune_mining_workspace_cache"
        )
        entered={"score":threading.Event(),"feed":threading.Event()}
        def recording(name,method):
            original=getattr(self.lab,method)
            def record(*args,**kwargs):
                if threading.current_thread().name==name: entered[name].set()
                return original(*args,**kwargs)
            return mock.patch.object(self.lab,method,side_effect=record)
        def run(name,call):
            try: results[name]=call("u1")
            except BaseException as error: results[name]=error
        lock=_ObservedLock(self.lab.lock,("score","feed"))
        # Each method is the first work done inside its reader's lock.
        with recording("score","_score_locked"), \
                recording("feed","_prune_feed_sessions"), \
                mock.patch.object(self.lab,"lock",lock):
            readers=[threading.Thread(target=run,name=name,args=(name,call))
                     for name,call in (("score",self.lab.score),
                                       ("feed",self.lab.feed_page))]
            for reader in readers: reader.start()
            try:
                for name in entered:
                    self.assertTrue(lock.attempted[name].wait(60),
                                    f"{name} never tried the lock")
                    self.assertFalse(entered[name].is_set(),
                                     f"{name} ran during promotion")
            finally:
                release.set()
                miner.join(120)
                for reader in readers: reader.join(120)
        for name,event in entered.items():
            self.assertTrue(event.is_set(),f"{name} never ran")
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
