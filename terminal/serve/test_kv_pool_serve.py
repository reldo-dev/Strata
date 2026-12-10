"""--kv-pool (PR #8908), the server's side: admission while the shared pool is full, decode-time preemption and the
re-queue with ids + out, BFREE / FREE, the overflow error, a restart while a request waits, and the READY "kvpool"
detection with its one fallback restart.

The real StrataEngine (and, for the HTTP cases, the real Service) run against serve/fake_kvpool_engine.py: a Python script
that speaks the engine's protocol and keeps a shared token budget the way the pool does.  No GPU.  Every test has a hard
time limit (faulthandler dumps every thread's stack and ends the run), so a hang fails instead of blocking.

A test that shows a finding of the review (kvpool-server-review.md) and fails today is marked expectedFailure with the
finding's number; remove the mark when the server is fixed.  On exp/kv-pool-fix the request-isolation, restart, cancel,
deadline and exhaustion findings are fixed and their marks are gone; F5 (priority), F8 (cache speed) and F11 (counting)
are not ownership bugs and stay marked.  The Isolation class holds the fix's own regression tests."""
import faulthandler
import json
import os
import random
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import fake_kvpool_engine as fk
from serve import server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, EngineKvPoolOverflow, Service, StrataEngine, serve

TEST_LIMIT_S = float(os.environ.get("STRATA_KVPOOL_TEST_LIMIT_S", "120"))


def _fake_popen(script):
    real = server.subprocess.Popen
    return mock.patch.object(server.subprocess, "Popen",
                             lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw))


class Req:
    """One request consumed the way Service consumes it: tokens until the generator ends, None heartbeats skipped; a
    cancel sets the request's Event and closes the generator (a client that left)."""

    def __init__(self, engine, ids, max_new, name=""):
        self.engine, self.ids, self.max_new, self.name = engine, list(ids), max_new, name
        self.cancel = threading.Event()
        self.tokens: list[int] = []
        self.outcome = None          # "completed" | "cancelled" | "closed" | "error"
        self.exc = None
        self.ends = 0                # how often the request ended (must be exactly 1)
        self.t_start = self.t_first = self.t_end = None
        self.close_after = None      # close the generator (no cancel) after this many tokens
        self.cancel_after = None     # cancel after this many tokens
        self.thread = None

    def run(self):
        self.t_start = time.monotonic()
        gen = None
        outcome, exc = None, None
        try:
            gen = self.engine.generate(self.ids, self.max_new, {}, self.cancel)
            for t in gen:
                if t is not None:
                    if self.t_first is None:
                        self.t_first = time.monotonic()
                    self.tokens.append(t)
                    if self.cancel_after is not None and len(self.tokens) >= self.cancel_after:
                        self.cancel.set()
                    if self.close_after is not None and len(self.tokens) >= self.close_after:
                        outcome = "closed"
                        break
                if self.cancel.is_set():
                    break
            if outcome is None:
                outcome = "cancelled" if self.cancel.is_set() else "completed"
        except Exception as e:  # noqa: BLE001 - recorded and checked by the test
            outcome, exc = "error", e
        finally:
            if gen is not None:
                try:
                    gen.close()
                except Exception as e:  # noqa: BLE001
                    if outcome != "error":
                        outcome, exc = "error", e
            self.outcome, self.exc = outcome, exc
            self.ends += 1
            self.t_end = time.monotonic()

    def start(self):
        self.thread = threading.Thread(target=self.run, name=f"req-{self.name}", daemon=True)
        self.thread.start()
        return self

    def join(self, timeout):
        self.thread.join(timeout)
        return not self.thread.is_alive()


class KvPoolCase(unittest.TestCase):
    """The real StrataEngine over the fake pooled engine."""

    def setUp(self):
        faulthandler.dump_traceback_later(TEST_LIMIT_S, exit=True)
        self.threads0 = set(threading.enumerate())
        self.engine = self.httpd = self.tmp = self.popen = None

    def start(self, slots=2, budget=4096, step=0.01, more=(), slab=64):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_kvpool.py"
        script.write_text(fk.script_text(), encoding="utf-8")
        self.log = Path(self.tmp.name) / "engine-events.log"
        self.log.write_text("")
        self.popen = _fake_popen(script)
        self.popen.start()                       # kept for the whole test: restart() spawns through it too
        args = (["--batch", str(slots)] if slots else []) + ["--fake-budget", str(budget), "--fake-step", str(step),
                                                             "--fake-slab", str(slab), "--log", str(self.log), *more]
        self.engine = StrataEngine("strata", args)
        self.engine.QUARANTINE_S = 3.0
        return self.engine

    def start_http(self):
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        try:
            if self.httpd:
                self.httpd.shutdown()
                self.httpd.server_close()
            if self.engine:
                self.engine.unload()
            if self.popen:
                self.popen.stop()
            self.assert_no_leaked_threads()
        finally:
            if self.tmp:
                self.tmp.cleanup()
            faulthandler.cancel_dump_traceback_later()

    def assert_no_leaked_threads(self, grace=6.0):
        end = time.monotonic() + grace
        while True:
            extra = [t for t in threading.enumerate() if t not in self.threads0 and t.is_alive()
                     and t.name != "strata-lifeline-anchor"]     # (one per process: serve/lifeline.py starts it once)
            if not extra or time.monotonic() > end:
                break
            time.sleep(0.05)
        self.assertEqual([t.name for t in extra], [], "threads still running after the engine was unloaded")

    # ---- helpers
    def events(self):
        return self.log.read_text().splitlines()

    def violations(self):
        return [line for line in self.events() if line.startswith("VIOLATION")]

    def wait_for(self, cond, timeout=10.0, what="condition"):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return
            time.sleep(0.01)
        self.fail(f"timed out waiting for {what}")

    def wait_event(self, pred, timeout=10.0, what="engine event"):
        self.wait_for(lambda: any(pred(line) for line in self.events()), timeout, what)

    def assert_clean_slots(self, grace=4.0):
        e = self.engine
        self.wait_for(lambda: not any(e.slot_busy) and not e.slot_claims and not e.slot_releasing, grace,
                      f"slots to be free (busy {e.slot_busy}, claims {e.slot_claims}, releasing {e.slot_releasing})")
        self.assertEqual((e.waiting, e.admitting), (0, 0))
        self.assertTrue(e.ctl.acquire(timeout=1.0), "the control lines are still held")
        e.ctl.release()

    def assert_prefix_of_reply(self, req, seed, length):
        reply = fk.reply_of(seed, length)
        self.assertEqual(req.tokens, reply[:len(req.tokens)],
                         f"{req.name}: the streamed tokens are not the uninterrupted reply (duplicate or missing piece)")

    def running(self, seed, length, n, max_new=None, name="busy"):
        """A request that decodes (alone it takes the solo path; the next request moves it to a slot)."""
        r = Req(self.engine, fk.structured(seed, length, n), max_new or length + 5, name).start()
        self.wait_event(lambda l: f" seed={seed} " in l + " " and l.startswith(("ADMIT", "GEN ")), what=f"{name} running")
        time.sleep(0.05)
        return r

    def bgen_lines(self, seed):
        return [line for line in self.events() if line.startswith("BGEN ") and f" seed={seed} " in line]


class Detection(KvPoolCase):
    """READY ... kvpool -> kv_pool_active; INFO kv_pool=1 -> kv_pool (BFREE / FREE are sent only then)."""

    def test_ready_and_info_turn_the_pool_on(self):
        e = self.start()
        self.assertTrue(e.kv_pool_active)
        self.assertTrue(e.kv_pool)
        self.assertEqual(e.batch, 2)

    def test_ready_without_kvpool_is_seen(self):
        e = self.start(more=("--fake-no-ready-kvpool", "--fake-no-info-kvpool"))
        self.assertFalse(e.kv_pool_active)
        self.assertFalse(e.kv_pool)

    def test_without_the_pool_no_bfree_is_sent(self):
        e = self.start(more=("--fake-no-ready-kvpool", "--fake-no-info-kvpool"))
        busy = self.running(1, 200, 100)
        r = Req(e, fk.structured(2, 50, 100), 50, "r")
        r.cancel_after = 3
        r.start()
        self.assertTrue(r.join(20))
        busy.cancel.set()
        self.assertTrue(busy.join(20))
        self.assert_clean_slots()
        self.assertFalse([l for l in self.events() if l.startswith(("BFREE", "FREE"))])


class FallbackStart(unittest.TestCase):
    """_start_engine_with_kv_pool_fallback: one restart without the pool when READY lacks "kvpool" or the start failed
    with the engine's own fallback words; never for another error, never for a lazy start."""

    class Eng:
        def __init__(self, active):
            self.kv_pool_active = active
            self.closed = False

        def close(self):
            self.closed = True

    def run_it(self, results, expected=True, lazy=False, cfg=None):
        calls = []

        def start_fn(c):
            calls.append(c)
            r = results[len(calls) - 1]
            if isinstance(r, BaseException):
                raise r
            return r
        made = []
        engine, cfg_out = server._start_engine_with_kv_pool_fallback(
            cfg or {"kv_pool": True}, expected_kv_pool=expected, lazy=lazy, start_fn=start_fn,
            make_non_pooled_fn=lambda: made.append(1) or {"kv_pool": False}, on_fallback_cfg=None)
        return engine, cfg_out, calls, made

    def test_ready_with_kvpool_starts_once(self):
        e = self.Eng(True)
        engine, cfg, calls, made = self.run_it([e])
        self.assertIs(engine, e)
        self.assertEqual((len(calls), made), (1, []))

    def test_ready_without_kvpool_closes_and_starts_once_more_without_it(self):
        first, second = self.Eng(False), self.Eng(False)
        engine, cfg, calls, made = self.run_it([first, second])
        self.assertTrue(first.closed)
        self.assertIs(engine, second)
        self.assertEqual(cfg, {"kv_pool": False})
        self.assertEqual(len(calls), 2, "exactly one more start, even when the second also lacks kvpool")

    def test_a_start_that_fails_with_the_fallback_words_is_retried_once(self):
        second = self.Eng(False)
        engine, cfg, calls, made = self.run_it([EngineDied("--kv-pool init failed (vmm)"), second])
        self.assertIs(engine, second)
        self.assertEqual(len(calls), 2)

    def test_another_start_failure_is_not_retried(self):
        with self.assertRaises(EngineDied):
            self.run_it([EngineDied("out of memory")])

    def test_a_stuck_engine_is_never_retried(self):
        with self.assertRaises(server.EngineStuck):
            self.run_it([server.EngineStuck("--kv-pool is off")])

    def test_lazy_or_not_expected_starts_once(self):
        for kw in ({"lazy": True}, {"expected": False}):
            with self.subTest(**kw):
                e = self.Eng(False)
                engine, cfg, calls, made = self.run_it([e], **kw)
                self.assertIs(engine, e)
                self.assertFalse(e.closed)
                self.assertEqual(len(calls), 1)


class RealFallbackStart(KvPoolCase):
    """The same with the real StrataEngine: an engine that fell back (READY without kvpool) is ended and the server
    starts once more with the non-pooled config."""

    def test_real_engine_without_kvpool_is_restarted_once(self):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_kvpool.py"
        script.write_text(fk.script_text(), encoding="utf-8")
        self.popen = _fake_popen(script)
        self.popen.start()
        started = []

        def start_fn(cfg):
            args = ["--batch", "2"] + (["--fake-no-ready-kvpool", "--fake-no-info-kvpool"])
            eng = StrataEngine("strata", args + (["--no-kv-pool"] if not cfg.get("kv_pool") else []))
            started.append(eng)
            return eng
        engine, cfg = server._start_engine_with_kv_pool_fallback(
            {"kv_pool": True}, expected_kv_pool=True, lazy=False, start_fn=start_fn,
            make_non_pooled_fn=lambda: {"kv_pool": False})
        self.engine = engine
        self.assertEqual(len(started), 2)
        self.assertIsNone(started[0].proc, "the first engine was not ended")
        self.assertIs(engine, started[1])
        self.assertIn("--no-kv-pool", engine.spawn[1])


class Admission(KvPoolCase):
    """ERR BGEN: kvpool full -> the request gives its slot and the control lines back and waits for a release."""

    def big_and_waiting(self, budget=1024, b_len=120, step=0.01):
        """B (600 tokens) decodes in a slot; A (600 tokens) is refused for the pool and waits."""
        e = self.start(budget=budget, step=step)
        b = self.running(11, b_len, 600, name="B")
        a = Req(e, fk.structured(12, 30, 600), 40, "A").start()
        self.wait_event(lambda l: l.startswith("ERRFULL") and "seed=12" in l, what="A refused for the pool")
        return e, a, b

    def test_a_refused_admission_waits_and_is_admitted_after_the_release(self):
        e, a, b = self.big_and_waiting(b_len=60)
        self.assertTrue(b.join(20))
        self.assertTrue(a.join(20), "A never ended")
        self.assertEqual((b.outcome, a.outcome), ("completed", "completed"), (b.exc, a.exc))
        self.assert_prefix_of_reply(a, 12, 30)
        self.assertEqual(a.tokens, fk.reply_of(12, 30))
        self.assertGreaterEqual(len(self.bgen_lines(12)) + len([l for l in self.events() if l.startswith("GEN ") and "seed=12" in l]), 2)
        self.assertGreater(a.t_first, b.t_end - 0.05, "A was admitted before B released its share")
        self.assert_clean_slots()
        self.assertEqual(self.violations(), [])

    def test_a_cancel_while_waiting_for_the_pool_ends_at_once(self):
        e, a, b = self.big_and_waiting(b_len=400)
        time.sleep(0.3)
        n_before = len(self.bgen_lines(12))
        t0 = time.monotonic()
        a.cancel.set()
        self.assertTrue(a.join(5))
        self.assertLess(a.t_end - t0, 1.5, "a cancelled request waited on")
        self.assertEqual(a.outcome, "cancelled")
        self.assertEqual(a.tokens, [])
        b.cancel.set()
        self.assertTrue(b.join(20))
        self.assert_clean_slots()
        self.assertEqual(len(self.bgen_lines(12)), n_before, "the cancelled request was sent again")
        self.assertEqual(self.violations(), [])

    def test_a_client_that_leaves_while_waiting_frees_everything(self):
        """The generator closed with no cancel Event (GeneratorExit at its heartbeat)."""
        e = self.start(budget=1024)
        b = self.running(11, 400, 600, name="B")
        gen = e.generate(fk.structured(12, 30, 600), 40, {}, threading.Event())
        beats = 0
        for t in gen:
            self.assertIsNone(t)
            beats += 1
            if any(l.startswith("ERRFULL") and "seed=12" in l for l in self.events()) and beats > 2:
                break
        gen.close()
        b.cancel.set()
        self.assertTrue(b.join(20))
        self.assert_clean_slots()
        self.assertEqual(self.violations(), [])

    def test_budget_exceeded_is_an_error_at_once(self):
        e = self.start(budget=1024)
        b = self.running(11, 400, 300, name="B")
        a = Req(e, fk.structured(12, 30, 1500), 40, "A").start()   # 1,516 tokens never fit 1,024
        self.assertTrue(a.join(5))
        self.assertEqual(a.outcome, "error")
        self.assertIsInstance(a.exc, ValueError)
        self.assertIn("kvpool budget exceeded", str(a.exc))
        b.cancel.set()
        self.assertTrue(b.join(20))
        self.assert_clean_slots()

    def test_a_pool_that_stays_full_with_nothing_else_running_ends_the_request(self):
        """Finding F3: "kvpool full" while no other slot is busy: _kvpool_wait_for_release returns at once (no other slot
        busy), the request takes the control lines again and sends the same BGEN (its whole prompt) again, with no bound
        and no pause - unlike a refused slot (#1994, BGEN_REFUSALS_MAX).  Expected: an error (or a bounded, paced retry)
        within a few seconds."""
        e = self.start(budget=4096)
        # max_tokens 1: never the solo path, so the BGEN is the request's only way in (any request is, while another waits)
        a = Req(e, fk.structured(12, 30, 300, flags=fk.ALWAYS_FULL), 1, "A").start()
        ended = a.join(5)
        sent = len(self.bgen_lines(12)) + len([l for l in self.events() if l.startswith("GEN ") and "seed=12" in l])
        print(f"\n[F3] admissions sent in 5 s while the pool stayed full: {sent}", flush=True)
        if not ended:
            a.cancel.set()
            self.assertTrue(a.join(5))
        self.assertTrue(ended, f"the request never ended ({sent} admissions in 5 s)")
        self.assertEqual(a.outcome, "error")

    def test_a_release_before_the_epoch_is_read_is_not_missed(self):
        """Finding F2 (three slots): the engine checked the pool while B still held it, B's release reached the server
        before A's "kvpool full" did, and A reads the release epoch only after the ERR: B's release is not counted.  A
        then waits for the next release although the pool has room (X keeps a slot busy, so the "nobody else busy" way
        out does not apply).  The fake engine prints B's end before the ERR to replay that order deterministically."""
        e = self.start(slots=3, budget=1400)
        x = self.running(10, 250, 100, name="X")                     # a long, small reply: keeps a slot busy ~2.5 s
        b = Req(e, fk.structured(11, 400, 700), 405, "B").start()
        self.wait_event(lambda l: l.startswith("ADMIT") and "seed=11" in l)
        self.wait_event(lambda l: l.startswith("ADMIT") and "seed=10" in l)
        a = Req(e, fk.structured(12, 20, 600, flags=fk.RACE), 25, "A").start()
        self.wait_event(lambda l: l.startswith("ERRFULL") and "seed=12" in l)
        t_err = time.monotonic()
        self.assertTrue(a.join(20))
        self.assertTrue(x.join(20))
        self.assertTrue(b.join(20))
        self.assertEqual(a.outcome, "completed", a.exc)
        self.assertLess(a.t_first - t_err, 1.0, f"A waited {a.t_first - t_err:.1f} s for a release that had happened "
                                                f"(X ended {x.t_end - t_err:.1f} s after the ERR)")


class CancelAtTheRefusal(KvPoolCase):
    def test_a_cancel_that_meets_the_pool_refusal_ends_as_cancelled(self):
        """Finding F14 (seen in the randomized test, seed 33 of 400): the client cancels just as "ERR BGEN: kvpool full"
        is read.  The kvpool branch (2649) needs `not cancel.is_set()`, the #1994 branch after it too, so the refusal is
        raised as a ValueError: the request ends as an error (a 400 / an error row) instead of as cancelled.  Played
        here deterministically: the cancel is set right before the refusal is raised."""
        e = self.start(budget=1024)
        b = self.running(11, 300, 600, name="B")
        a = Req(e, fk.structured(12, 30, 600), 40, "A")
        real = e._control

        def control(cancel, *args, **kw):
            try:
                yield from real(cancel, *args, **kw)
            except ValueError as err:
                if "kvpool full" in str(err) and cancel is a.cancel:
                    cancel.set()
                raise
        with mock.patch.object(e, "_control", control):
            a.start()
            self.assertTrue(a.join(10))
        b.cancel.set()
        self.assertTrue(b.join(20))
        self.assert_clean_slots()
        self.assertEqual(a.outcome, "cancelled", a.exc)


class AdmissionAccounting(KvPoolCase):
    def test_the_queue_deadline_still_applies_while_waiting_for_the_pool(self):
        """Finding F4: the queue deadline (queue_timeout_s, cancel._strata_queue_deadline) is cleared once the first BGEN
        is sent and the request is reported as started ("reading"); a request then refused for the pool waits with no
        deadline at all, for as long as another slot is busy."""
        e = self.start(budget=1024)
        b = self.running(11, 300, 600, name="B")                   # ~3 s of decoding
        a = Req(e, fk.structured(12, 30, 600), 40, "A")
        a.cancel._strata_queue_deadline = time.monotonic() + 1.0
        a.start()
        self.assertTrue(a.join(20))
        self.assertTrue(b.join(20))
        self.assertEqual(a.outcome, "error", f"A waited {a.t_end - a.t_start:.1f} s past a 1 s queue deadline")
        self.assertIsInstance(a.exc, server.QueueWaitExpired)

    @unittest.expectedFailure
    def test_a_request_waiting_for_the_pool_is_counted(self):
        """Finding F11: a request that waits for the pool is in neither `waiting` (control lines) nor `admitting` (a
        slot), and its slot_live row is gone: the Monitor and /v1/status show it nowhere, and the "alone" tests read the
        busy slot's request as alone - with the engine's slot cache it hops to the solo path and back (up to
        SOLO_AGAIN_MAX) while the waiting request sends its whole prompt again each time."""
        e = self.start(budget=1024, more=("--fake-slotcache",))
        b = self.running(11, 300, 600, name="B")
        a = Req(e, fk.structured(12, 30, 600), 40, "A").start()
        self.wait_event(lambda l: l.startswith("ERRFULL") and "seed=12" in l)
        time.sleep(0.3)
        counted = e.waiting + e.admitting
        self.assertTrue(a.join(20))
        self.assertTrue(b.join(20))
        ev = self.events()
        hops = sum(1 for l in ev if l.startswith("GEN ") and " seed=11 " in l) - 1
        refused = sum(1 for l in ev if l.startswith("ERRFULL") and "seed=12" in l)
        print(f"\n[F11] B's hops back to the solo path while A waited: {hops}; A's refused admissions: {refused}", flush=True)
        self.assertEqual(a.tokens, fk.reply_of(12, 30))
        self.assertGreaterEqual(counted, 1, "the waiting request is counted nowhere")


class Preemption(KvPoolCase):
    """BDONE <slot> <n> preempt -> the request is re-queued with ids + out and continues where it stopped."""

    def ticker(self, interval, seed0=500):
        """short requests one after another (each one's end is a release the waiting requests wake for); stop() ends it"""
        stop, made = threading.Event(), []

        def run():
            i = 0
            while not stop.is_set():
                r = Req(self.engine, fk.structured(seed0 + i, 4, 40), 6, f"tick{i}").start()
                made.append(r)
                r.join(10)
                i += 1
                stop.wait(interval)
        t = threading.Thread(target=run, name="ticker", daemon=True)
        t.start()

        def end():
            stop.set()
            t.join(20)
            for r in made:
                self.assertTrue(r.join(10))
                self.assertEqual(r.outcome, "completed", r.exc)
                self.assertEqual(r.tokens, fk.reply_of(r.ids[1], 4))
        return end

    def preempted_times(self, times, step=0.01):
        """A is preempted after its first slot token `times` times; a long request keeps it out of the solo path and
        short ones end now and then (the releases it waits for).  Three slots."""
        e = self.start(slots=3, budget=8192, step=step)
        busy = self.running(11, 2000, 200, name="busy")
        stop_ticks = self.ticker(0.05)
        ids = fk.structured(12, 40, 300, flags=fk.PREEMPT_N, arg=times)
        a = Req(e, ids, 60, "A").start()
        self.assertTrue(a.join(60))
        stop_ticks()
        busy.cancel.set()
        self.assertTrue(busy.join(20))
        return e, a, ids

    def test_a_preempted_request_resumes_exactly(self):
        e, a, ids = self.preempted_times(3)
        self.assertEqual(a.outcome, "completed", a.exc)
        self.assertEqual(a.tokens, fk.reply_of(12, 40), "duplicate or missing tokens across preemptions")
        self.assertEqual(len([l for l in self.events() if l.startswith("PREEMPT") and "forced" in l]), 3)
        # each re-admission sends the prompt and every token out so far, and how often it was preempted
        resumed = [l for l in self.bgen_lines(12) if " k=0 " not in l]
        self.assertEqual([l.split("preempts=")[1].split()[0] for l in resumed], ["1", "2", "3"], resumed)
        for line in resumed:
            n = int(line.split(" n=")[1].split()[0])
            k = int(line.split(" k=")[1].split()[0])
            self.assertEqual(n, len(ids) + k, "the re-queued prompt is not ids + out")
        self.assertEqual(e.kv_pool_preemptions, 3)
        self.assert_clean_slots()
        self.assertEqual(self.violations(), [])

    def test_repeated_preemption_has_no_server_side_bound(self):
        """Finding F6 (documented, passes): the server re-queues a preempted request every time (preempts=K grows); only
        the engine's STRATA_KVPOOL_MAX_PREEMPTS / resume guard limit it, and its fallback_lifo ignores both when every
        candidate is guarded.  Twelve preemptions in a row: the reply is still exact."""
        e, a, ids = self.preempted_times(12, step=0.005)
        self.assertEqual(a.outcome, "completed", a.exc)
        self.assertEqual(a.tokens, fk.reply_of(12, 40))
        self.assertIn("preempts=12", self.bgen_lines(12)[-1])
        self.assertEqual(e.kv_pool_preemptions, 12)
        self.assert_clean_slots()

    def test_growth_preempts_and_both_complete(self):
        """Two requests whose prompts fit together but whose replies do not: the engine preempts one when the other
        grows; both end with their whole uninterrupted replies."""
        e = self.start(budget=1200)
        a = Req(e, fk.structured(21, 120, 500), 125, "A")
        b = Req(e, fk.structured(22, 120, 500), 125, "B")
        with e.ctl:                                  # both wait first: neither takes the solo path
            a.start(); b.start()
            self.wait_for(lambda: e.waiting >= 2)
        self.assertTrue(a.join(40))
        self.assertTrue(b.join(40))
        self.assertEqual((a.outcome, b.outcome), ("completed", "completed"), (a.exc, b.exc))
        self.assertEqual(a.tokens, fk.reply_of(21, 120))
        self.assertEqual(b.tokens, fk.reply_of(22, 120))
        self.assertTrue([l for l in self.events() if l.startswith("PREEMPT")], "the budget did not force a preemption")
        self.assert_clean_slots()
        self.assertEqual(self.violations(), [])

    def test_a_preempted_request_cancelled_while_it_waits_ends_at_once(self):
        e = self.start(budget=4096)
        busy = self.running(11, 400, 200, 405)
        # preempted after its first slot token: it then waits for a release while "busy" decodes
        a = Req(e, fk.structured(12, 40, 300, flags=fk.PREEMPT_N, arg=1), 60, "A").start()
        self.wait_event(lambda l: l.startswith("PREEMPT") and "forced" in l)
        time.sleep(0.2)
        t0 = time.monotonic()
        a.cancel.set()
        self.assertTrue(a.join(5))
        self.assertLess(a.t_end - t0, 1.5)
        self.assertIn(a.outcome, ("cancelled", "completed"))
        self.assert_prefix_of_reply(a, 12, 40)
        busy.cancel.set()
        self.assertTrue(busy.join(20))
        self.assert_clean_slots()
        self.assertEqual(self.violations(), [])

    @unittest.expectedFailure
    def test_a_preempted_request_goes_before_a_later_arrival(self):
        """Finding F5: a preempted request waits for the next release and then queues for the control lines like a new
        one; a request that arrives after the preemption takes the room the preemption freed.  Expected (as vLLM
        does): the preempted request is re-admitted first."""
        e = self.start(budget=4096)
        busy = self.running(11, 300, 200, 305)
        p = Req(e, fk.structured(12, 40, 300, flags=fk.PREEMPT_N, arg=1), 60, "P").start()
        self.wait_event(lambda l: l.startswith("PREEMPT") and "forced" in l)
        time.sleep(0.05)
        n = Req(e, fk.structured(13, 10, 100), 15, "N").start()
        for r in (p, n, busy):
            self.assertTrue(r.join(30))
        order = [l for l in self.events() if l.startswith(("BGEN ", "GEN "))
                 and (" seed=12 " in l and " k=0 " not in l or " seed=13 " in l)]
        self.assertIn("seed=12", order[0], order)


class Cancellation(KvPoolCase):
    def test_a_cancel_in_a_slot_frees_its_share_after_bdone(self):
        e = self.start(budget=4096)
        busy = self.running(11, 300, 200, 305)
        a = Req(e, fk.structured(12, 200, 300), 205, "A")
        a.cancel_after = 5
        a.start()
        self.assertTrue(a.join(20))
        self.assertEqual(a.outcome, "cancelled")
        self.assert_prefix_of_reply(a, 12, 200)
        slot = int(next(l for l in self.events() if l.startswith("ADMIT") and "seed=12" in l).split()[1])
        self.wait_event(lambda l: l == f"BFREE {slot}", what="BFREE of the cancelled slot")
        ev = self.events()
        i_done = next(i for i, l in enumerate(ev) if l.startswith(f"BDONE {slot} ") and "seed=12" in l)
        i_free = ev.index(f"BFREE {slot}")
        self.assertLess(i_done, i_free, "BFREE before the slot's BDONE")
        busy.cancel.set()
        self.assertTrue(busy.join(20))
        self.assert_clean_slots()
        self.assertEqual(self.violations(), [])

    def test_a_cancel_during_the_prompt_read_leaves_the_engine_in_step(self):
        e = self.start(budget=8192, step=0.05)
        busy = self.running(11, 300, 200, 305)
        a = Req(e, fk.structured(12, 30, 3000), 40, "A").start()       # ~47 chunks of 25 ms
        self.wait_event(lambda l: l.startswith("BGEN ") and "seed=12" in l)
        time.sleep(0.2)
        a.cancel.set()
        self.assertTrue(a.join(10))
        self.assertEqual(a.tokens, [])
        c = Req(e, fk.structured(13, 10, 100), 15, "C").start()
        self.assertTrue(c.join(20))
        self.assertEqual(c.tokens, fk.reply_of(13, 10))
        busy.cancel.set()
        self.assertTrue(busy.join(20))
        self.assert_clean_slots()
        self.assertEqual(self.violations(), [])

    @unittest.expectedFailure
    def test_a_server_side_stop_keeps_the_slots_conversation(self):
        """Finding F8 (speed, not correctness): a request whose consumer stops early without a cancel (a stop string, a
        repeat stop) goes through _release_slot_when_done, which sends BFREE once BDONE is in and forgets what the slot
        held: the conversation's next turn reads its prompt from token 0.  Without the pool the slot keeps it."""
        e = self.start(budget=8192)
        busy = self.running(11, 300, 200, 305)
        a = Req(e, fk.structured(12, 200, 300), 205, "A")
        a.close_after = 5
        a.start()
        self.assertTrue(a.join(20))
        slot = int(next(l for l in self.events() if l.startswith("ADMIT") and "seed=12" in l).split()[1])
        self.wait_for(lambda: not e.slot_busy[slot])
        busy.cancel.set()
        self.assertTrue(busy.join(20))
        self.assertNotIn(f"BFREE {slot}", self.events())
        self.assertTrue(e.slot_held[slot], "the slot's conversation was forgotten")


class OverflowAndErrors(KvPoolCase):
    def test_a_slot_overflow_is_an_error_and_the_server_keeps_serving(self):
        e = self.start(budget=8192)
        busy = self.running(11, 200, 200, 205)
        a = Req(e, fk.structured(12, 30, 300, flags=fk.OVERFLOW), 40, "A").start()
        self.assertTrue(a.join(10))
        self.assertEqual(a.outcome, "error")
        self.assertIsInstance(a.exc, EngineKvPoolOverflow)
        self.assert_prefix_of_reply(a, 12, 30)
        c = Req(e, fk.structured(13, 10, 100), 15, "C").start()
        self.assertTrue(c.join(10))
        self.assertEqual(c.tokens, fk.reply_of(13, 10))
        busy.cancel.set()
        self.assertTrue(busy.join(20))
        self.assert_clean_slots()
        self.assertEqual(self.violations(), [])

    def test_an_admission_overflow_is_an_error_and_frees_the_slot(self):
        e = self.start(budget=8192)
        busy = self.running(11, 200, 200, 205)
        a = Req(e, fk.structured(12, 30, 300, flags=fk.ADMIT_OVERFLOW), 40, "A").start()
        self.assertTrue(a.join(10))
        self.assertIsInstance(a.exc, EngineKvPoolOverflow)
        c = Req(e, fk.structured(13, 10, 100), 15, "C").start()
        self.assertTrue(c.join(10))
        self.assertEqual(c.tokens, fk.reply_of(13, 10))
        busy.cancel.set()
        self.assertTrue(busy.join(20))
        self.assert_clean_slots()

    def test_a_slot_alone_over_the_budget_ends_with_an_error(self):
        e = self.start(budget=8192)
        busy = self.running(11, 200, 200, 205)
        a = Req(e, fk.structured(12, 30, 300, flags=fk.ALONE_FULL), 40, "A").start()
        self.assertTrue(a.join(10))
        self.assertIsInstance(a.exc, ValueError)
        self.assertIn("kvpool full", str(a.exc))
        busy.cancel.set()
        self.assertTrue(busy.join(20))
        self.assert_clean_slots()

    def test_a_solo_admission_refused_for_the_pool_waits_like_a_slot_one(self):
        """Finding F7: the engine answers a GEN (the solo path) with "ERR GEN: kvpool full" too.  generate_batched only
        catches it around a BGEN: on the solo path the ValueError ends the request, which the HTTP layer answers as a
        400 invalid request."""
        e = self.start(budget=8192)
        a = Req(e, fk.structured(12, 30, 300, flags=fk.SOLO_FULL), 40, "A").start()
        self.assertTrue(a.join(10))
        self.assertEqual(a.outcome, "completed", a.exc)


class OverflowHttp(KvPoolCase):
    """The overflow through Service and each API: a 503 (or the stream's error frame), and the next request works."""

    def chat(self, text, stream=False, max_tokens=40):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "none",
                "stream": stream}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def long_in_background(self):
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("r", self.chat("LONGREPLY please", max_tokens=200)), daemon=True)
        t.start()
        self.wait_event(lambda l: l.startswith(("ADMIT", "GEN ")), what="the long request started")
        time.sleep(0.1)
        return t, out

    def test_kvpool_full_without_batch_slots_is_a_503(self):
        """--kv-pool without --batch: "ERR GEN: kvpool full" was a 400 (invalid request); with --batch it is a 503."""
        for slots in (0, 2):
            with self.subTest(slots=slots):
                self.start(slots=slots, budget=65536)
                self.engine._model_eos_ids = {fk.BYTE_EOS, fk.EOS}
                self.start_http()
                code, body = self.chat("KVALWAYSFULL hello")
                self.assertEqual(code, 503, body)
                code, body = self.chat("fine again")
                self.assertEqual(code, 200, body)
                self.httpd.shutdown()
                self.httpd.server_close()
                self.httpd = None
                self.engine.unload()
                self.engine = None
                self.popen.stop()
                self.popen = None
                self.tmp.cleanup()
                self.tmp = None

    def test_slot_overflow_over_http(self):
        self.start(budget=65536, step=0.03)
        self.engine._model_eos_ids = {fk.BYTE_EOS, fk.EOS}
        self.start_http()
        t, out = self.long_in_background()
        code, body = self.chat("KVOVERFLOW hello")
        self.assertEqual(code, 503, body)
        self.assertIn("kvpool resident VRAM overflow", body)
        code, body = self.chat("KVOVERFLOW hello", stream=True)      # (fired once: this one is a plain reply)
        self.assertEqual(code, 200)
        t.join(30)
        self.assertEqual(out["r"][0], 200)
        code, body = self.chat("fine again")
        self.assertEqual(code, 200)
        self.assertIn("ok, done.", body)
        self.assert_clean_slots()

    def test_slot_overflow_in_a_stream_is_an_error_frame(self):
        self.start(budget=65536, step=0.03)
        self.engine._model_eos_ids = {fk.BYTE_EOS, fk.EOS}
        self.start_http()
        t, out = self.long_in_background()
        code, body = self.chat("KVOVERFLOW stream", stream=True)
        self.assertEqual(code, 200)
        self.assertIn('data: {"error": ', body)
        self.assertIn("kvpool resident VRAM overflow", body)
        self.assertTrue(body.endswith("data: [DONE]\n\n"), body[-200:])
        t.join(30)
        code, body = self.chat("fine again")
        self.assertEqual(code, 200)
        self.assert_clean_slots()

    def test_solo_overflow_in_the_batched_server_is_a_503(self):
        self.start(budget=65536)
        self.engine._model_eos_ids = {fk.BYTE_EOS, fk.EOS}
        self.start_http()
        code, body = self.chat("KVSOLOOVF hello")
        self.assertEqual(code, 503, body)
        code, body = self.chat("fine again")
        self.assertEqual(code, 200, body)

    def test_overflow_without_batch_slots_is_a_503(self):
        """Finding F9: without --batch the request runs in StrataEngine.generate(), whose ERR branch raises a plain
        ValueError for every ERR line: the pool's overflow reaches the client as a 400 invalid request."""
        self.start(slots=0, budget=65536)
        self.engine._model_eos_ids = {fk.BYTE_EOS, fk.EOS}
        self.start_http()
        code, body = self.chat("KVSOLOOVF hello")
        self.assertEqual(code, 503, body)


class Restart(KvPoolCase):
    def test_a_restart_while_a_request_waits_for_the_pool(self):
        """Finding F1: A waits for the pool (ERR kvpool full); the engine restarts.  _kvpool_wait_for_release returns,
        A takes the control lines of the NEW engine but keeps `born`, `lines_q` and `sq` of the old one: its BGEN goes
        to the new engine while it reads the old engine's line queue.  A ends with EngineDied, but its slot of the new
        engine stays busy and claimed for good, and the new engine's answer (T / DONE / BADM) is left on the control
        lines for the next request to read as its own."""
        e = self.start(budget=1024, step=0.01)
        b = self.running(11, 400, 600, name="B")
        a = Req(e, fk.structured(12, 30, 600), 40, "A").start()
        self.wait_event(lambda l: l.startswith("ERRFULL") and "seed=12" in l)
        time.sleep(0.2)
        e.restart()
        self.assertTrue(b.join(20))
        self.assertTrue(a.join(20), "A never ended after the restart")
        print(f"\n[F1] A after the restart: {a.outcome} {type(a.exc).__name__ if a.exc else ''} {a.exc or ''}; "
              f"slots of the new engine: busy {e.slot_busy}, claims {e.slot_claims}", flush=True)
        c = Req(e, fk.structured(13, 10, 100), 15, "C").start()
        self.assertTrue(c.join(20))
        print(f"[F1] next request C: {c.outcome} {c.exc or ''} tokens {c.tokens[:6]}... (expected {fk.reply_of(13, 10)[:6]}...)",
              flush=True)
        self.assertEqual(c.tokens, fk.reply_of(13, 10), "the next request read another request's lines")
        self.assert_clean_slots()

    def test_the_engine_dies_while_a_request_waits_for_the_pool(self):
        """No restart: the slot's request fails with EngineDied, and the waiting one ends with EngineDied (a clean 503)
        once no other slot is busy - it is not left waiting."""
        e = self.start(budget=1024, step=0.01)
        b = self.running(11, 400, 600, name="B")
        a = Req(e, fk.structured(12, 30, 600), 40, "A").start()
        self.wait_event(lambda l: l.startswith("ERRFULL") and "seed=12" in l)
        time.sleep(0.2)
        e.proc.kill()
        self.assertTrue(b.join(10))
        self.assertTrue(a.join(10), "A kept waiting for a dead engine")
        self.assertIsInstance(b.exc, EngineDied)
        self.assertIsInstance(a.exc, EngineDied)
        self.assertFalse(any(e.slot_busy))

    def test_a_restart_while_a_preempted_request_waits(self):
        """The preempted request goes on with the new engine from ids + out (its loop takes the control lines again
        and notes the new engine): the reply stays exact and nothing leaks."""
        e = self.start(budget=4096, step=0.01)
        b = self.running(11, 400, 300, name="B")
        a = Req(e, fk.structured(12, 40, 3000, flags=fk.PREEMPT_N, arg=1), 60, "A")
        a.start()
        self.wait_event(lambda l: l.startswith("PREEMPT") and "forced" in l)
        e.restart()
        self.assertTrue(b.join(20))
        self.assertTrue(a.join(20))
        self.assertIn(a.outcome, ("completed", "error"), a.exc)
        self.assert_prefix_of_reply(a, 12, 40)
        c = Req(e, fk.structured(13, 10, 100), 15, "C").start()
        self.assertTrue(c.join(20))
        self.assertEqual(c.tokens, fk.reply_of(13, 10))
        self.assert_clean_slots()


class Isolation(KvPoolCase):
    """exp/kv-pool-fix: request ownership across engine restarts, cancels and a full pool.  A request reads only its own
    reply (a prefix of it; the whole of it when it completed), however the engine and the other requests behave; after
    any of it the next requests are exact and the slots, claims, waiters and control lines are free."""

    ALLOWED_ERRORS = (EngineDied, server.EngineClosing, server.GpuBusy, server.QueueWaitExpired)

    def check_own(self, req, seed, length):
        self.assertEqual(req.ends, 1, req.name)
        self.assert_prefix_of_reply(req, seed, length)
        if req.outcome == "completed":
            self.assertEqual(req.tokens, fk.reply_of(seed, length), f"{req.name}: completed but not its whole reply")
        elif req.outcome == "error":
            self.assertIsInstance(req.exc, self.ALLOWED_ERRORS, f"{req.name}: {type(req.exc).__name__}: {req.exc}")

    def recovers(self, seeds=(90, 91)):
        """The next requests (two at once, so a slot admission runs) read exactly their own replies."""
        e = self.engine
        reqs = [Req(e, fk.structured(s, 12, 100 + 40 * i), 17, f"next{s}").start() for i, s in enumerate(seeds)]
        for r in reqs:
            self.assertTrue(r.join(20), f"{r.name} never ended")
        for r, s in zip(reqs, seeds):
            self.assertEqual((r.outcome, r.tokens), ("completed", fk.reply_of(s, 12)),
                             f"{r.name} after the event: {r.exc!r}")
        self.assert_clean_slots()
        self.assertEqual(getattr(e, "stale_frames", 0), 0, "frames for a slot nobody held")

    def test_a_restart_while_two_requests_wait_for_the_pool(self):
        e = self.start(budget=1024, step=0.01)
        b = self.running(11, 400, 600, name="B")
        a1 = Req(e, fk.structured(12, 30, 600), 40, "A1").start()
        a2 = Req(e, fk.structured(13, 30, 500), 40, "A2").start()
        self.wait_event(lambda l: l.startswith("ERRFULL") and "seed=12" in l)
        time.sleep(0.2)
        e.restart()
        for r, s, n in ((b, 11, 400), (a1, 12, 30), (a2, 13, 30)):
            self.assertTrue(r.join(20), f"{r.name} never ended")
            self.check_own(r, s, n)
        self.recovers()
        self.assertEqual(self.violations(), [])

    def test_a_restart_during_a_slot_admissions_prompt_read(self):
        e = self.start(budget=8192, step=0.01)
        b = self.running(11, 300, 200, name="B")
        a = Req(e, fk.structured(12, 30, 3000), 40, "A").start()     # 47 chunks of 64: about half a second of reading
        self.wait_event(lambda l: l.startswith("BGEN") and "seed=12" in l, what="A's admission")
        time.sleep(0.1)
        e.restart()
        for r, s, n in ((b, 11, 300), (a, 12, 30)):
            self.assertTrue(r.join(20), f"{r.name} never ended")
            self.check_own(r, s, n)
        self.recovers()
        self.assertEqual(self.violations(), [])

    def test_a_restart_during_a_solo_leg(self):
        e = self.start(budget=4096, step=0.01)
        a = Req(e, fk.structured(12, 300, 200), 305, "A").start()
        self.wait_for(lambda: len(a.tokens) >= 5, what="A decoding alone")
        e.restart()
        self.assertTrue(a.join(20))
        self.check_own(a, 12, 300)
        self.recovers()
        self.assertEqual(self.violations(), [])

    def test_a_cancel_while_waiting_then_a_restart(self):
        e = self.start(budget=1024, step=0.01)
        b = self.running(11, 400, 600, name="B")
        a = Req(e, fk.structured(12, 30, 600), 40, "A").start()
        self.wait_event(lambda l: l.startswith("ERRFULL") and "seed=12" in l)
        a.cancel.set()
        self.assertTrue(a.join(5))
        self.assertEqual((a.outcome, a.tokens), ("cancelled", []))
        e.restart()
        self.assertTrue(b.join(20))
        self.check_own(b, 11, 400)
        self.recovers()

    def test_a_pool_that_stays_full_ends_with_a_503_and_the_next_requests_are_exact(self):
        """Pool exhaustion is handled without ending the engine: the request that can not get room is refused (GpuBusy,
        a 503 with Retry-After) after a few paced tries, and the engine serves the next requests."""
        e = self.start(budget=4096)
        proc0 = e.proc
        a = Req(e, fk.structured(12, 30, 200, flags=fk.ALWAYS_FULL), 40, "A").start()
        self.assertTrue(a.join(10))
        self.assertEqual(a.outcome, "error")
        self.assertIsInstance(a.exc, server.GpuBusy)
        self.assertEqual(a.tokens, [])
        self.assertIs(e.proc, proc0, "the engine was restarted")
        self.assertTrue(e.alive())
        self.recovers()

    # ---- the second review's findings (exp/kv-pool-fix, 81da56f): each failed before its fix

    def test_a_refused_request_keeps_its_queue_deadline_while_it_waits_for_the_lines(self):
        """A is refused with nothing else running; in its pause C takes the control lines for a long read.  A's 1 s
        queue deadline ends it near 1 s (it waited for C's whole read, 9.4 s, and could then run late)."""
        e = self.start(budget=8192, step=0.2)
        a = Req(e, fk.structured(12, 30, 200, flags=fk.ALWAYS_FULL), 40, "A")
        a.cancel._strata_queue_deadline = time.monotonic() + 1.0
        a.start()
        self.wait_event(lambda l: l.startswith("ERRFULL") and "seed=12" in l)
        c = Req(e, fk.structured(13, 5, 3000), 10, "C").start()
        self.assertTrue(a.join(30))
        self.assertTrue(c.join(30))
        self.assertIsInstance(a.exc, server.QueueWaitExpired)
        self.assertLess(a.t_end - a.t_start, 2.0, "A waited past its queue deadline for the control lines")
        self.check_own(c, 13, 5)

    def test_a_later_pass_on_the_same_request_has_no_stale_pool_deadline(self):
        """Service runs several passes of one request on one cancel Event (the thinking budget's wrap-up).  Pass 1 is
        admitted at once; pass 2 is refused for the pool after pass 1's deadline: it waits for the release and
        completes (it failed at once with QueueWaitExpired)."""
        e = self.start(budget=1024, step=0.01)
        cancel = threading.Event()
        cancel._strata_queue_deadline = time.monotonic() + 0.5
        first = [t for t in e.generate(fk.structured(12, 5, 100), 10, {}, cancel) if t is not None]
        self.assertEqual(first, fk.reply_of(12, 5))
        time.sleep(0.6)
        b = self.running(11, 200, 600, name="B")
        a = Req(e, fk.structured(13, 20, 600), 25, "A2")
        a.cancel = cancel
        a.start()
        self.assertTrue(a.join(20))
        self.assertTrue(b.join(20))
        self.assertEqual((a.outcome, a.tokens), ("completed", fk.reply_of(13, 20)), a.exc)

    def restart_just_before_the_send(self, e, req, name):
        """Restart the engine (on another thread, waited for) while `req` holds the control lines, just before its
        admission line is sent: inside its call of `name` (a method it calls then)."""
        real, fired = getattr(e, name), []

        def hook(*args, **kw):
            if threading.current_thread() is req.thread and not fired:
                fired.append(1)
                t = threading.Thread(target=e.restart)
                t.start()
                t.join(30)
            return real(*args, **kw)
        return mock.patch.object(e, name, hook), fired

    def test_a_restart_between_taking_the_lines_and_the_send(self):
        """The admission went to the new engine while the request read the old one's queue: the next request read its
        token (on the pull request's server too; this window is older than the pool).  Now it ends unsent."""
        for name in ("_kvpool_epoch", "pen_from_key"):
            with self.subTest(at=name):
                e = self.start(budget=8192, step=0.01)
                b = self.running(11, 300, 200, name="B")
                a = Req(e, fk.structured(12, 30, 300), 40, "A")
                p, fired = self.restart_just_before_the_send(e, a, name)
                with p:
                    a.start()
                    self.assertTrue(a.join(20), "A never ended")
                    self.assertTrue(b.join(20), "B never ended")
                self.assertEqual(fired, [1])
                self.check_own(a, 12, 30)
                self.check_own(b, 11, 300)
                self.recovers()
                self.assertEqual(self.violations(), [])
                self.engine.unload()
                self.engine = None
                self.popen.stop()
                self.popen = None
                self.tmp.cleanup()
                self.tmp = None

    def test_a_restart_after_the_check_and_before_the_write(self):
        """An outside audit (unittest file audit_restart_gap.py): a restart that finishes between _send_for's check and
        the write.  Before the fix A's BGEN went to the new engine, and the next request C read A's reply ([124000])."""
        e = self.start(budget=8192, step=0.01)
        b = self.running(11, 300, 200, name="B")
        a = Req(e, fk.structured(12, 30, 300), 40, "A")
        real, fired, errors = e._send, [], []

        def restart():
            try:
                e.restart()
            except Exception as exc:                    # noqa: BLE001 (recorded, then asserted empty)
                errors.append(repr(exc))

        def hook(text):
            if threading.current_thread() is a.thread and text.startswith(("BGEN ", "GEN ")) and not fired:
                fired.append(text.split()[0])
                t = threading.Thread(target=restart)
                t.start()
                t.join(15)
                self.assertFalse(t.is_alive(), "the restart did not finish")
                self.assertFalse(errors, errors)
            return real(text)
        with mock.patch.object(e, "_send", hook):
            a.start()
            self.assertTrue(a.join(20), "A never ended")
            self.assertTrue(b.join(20), "B never ended")
        self.assertTrue(fired, "the restart point was never reached")
        self.assertEqual(a.outcome, "error")
        self.assertIsInstance(a.exc, self.ALLOWED_ERRORS)
        self.assertEqual(a.tokens, [])
        c = Req(e, fk.structured(13, 10, 100), 15, "C").start()
        self.assertTrue(c.join(20))
        self.assertEqual(c.tokens, fk.reply_of(13, 10), "C read another request's reply")
        self.recovers()
        self.assert_clean_slots()

    def test_a_stop_is_checked_at_the_write(self):
        """_control's STOP (and every _send_for line) is checked again under the write lock: after a restart that
        finished since the request's own check, nothing is written to the new engine."""
        e = self.start(budget=8192, step=0.01)
        old = e.lines
        e.restart()
        sent = []
        with mock.patch.object(e.proc.stdin, "write", side_effect=lambda x: sent.append(x)):
            with self.assertRaises(EngineDied):
                e._send_if(lambda: old is e.lines and not getattr(e, "starting", False), "STOP")
            with self.assertRaises(EngineDied):
                e._send_for(e.gen - 1, "BSTOP 0")
        self.assertEqual(sent, [])
        self.recovers()
        self.assert_clean_slots()

    RESTART_SEEDS = int(os.environ.get("STRATA_KVPOOL_RESTART_SEEDS", "8"))

    def one_restart(self, seed):
        """Requests of every kind (slot, solo, pool-refused, preempted, cancelled) and a restart at a random moment."""
        faulthandler.dump_traceback_later(90, exit=True)        # (per seed: the test's own limit is for one seed's worth)
        rng = random.Random(seed)
        e = self.start(slots=rng.choice([2, 3]), budget=rng.choice([1024, 2048]), step=0.004,
                       more=["--fake-seed", str(seed), "--fake-p-preempt", str(rng.choice([0.0, 0.02])),
                             "--fake-p-full", str(rng.choice([0.0, 0.2]))])
        reqs = []
        for i in range(rng.randint(3, 6)):
            rseed = 20 + seed * 10 + i
            length, n = rng.randint(5, 60), rng.choice([100, 300, 600, 900])
            flags = rng.choice([0, 0, 0, fk.PREEMPT_N, fk.SOLO_FULL])
            r = Req(e, fk.structured(rseed, length, n, flags=flags, arg=1), length + 5, f"s{seed}r{i}")
            r.seed, r.length = rseed, length
            if rng.random() < 0.2:
                r.cancel_after = rng.randint(1, 4)
            reqs.append(r.start())
            time.sleep(rng.uniform(0, 0.05))
        time.sleep(rng.uniform(0, 0.3))
        e.restart()
        for r in reqs:
            self.assertTrue(r.join(30), f"seed {seed}: {r.name} never ended")
            self.check_own(r, r.seed, r.length)
        self.recovers(seeds=(seed * 10 + 1000, seed * 10 + 1001))
        self.assertEqual(self.violations(), [], f"seed {seed}")

    def test_random_restarts(self):
        for seed in range(self.RESTART_SEEDS):
            with self.subTest(seed=seed):
                try:
                    self.one_restart(seed)
                finally:
                    if self.engine:
                        self.engine.unload()
                        self.engine = None
                    if self.popen:
                        self.popen.stop()
                        self.popen = None
                    self.assert_no_leaked_threads()
                    if self.tmp:
                        self.tmp.cleanup()
                        self.tmp = None


class Randomized(KvPoolCase):
    """Seeded random sequences of arrivals, cancels, closes, pool-full answers, preemptions and releases.  Invariants:
    every request ends exactly once (completed, cancelled/closed or an allowed error) within its time limit; its streamed
    tokens are a prefix of its uninterrupted reply (the whole reply when it completed); the slots, claims, waiters and
    the control lines are free afterwards; the engine saw no protocol violation; no thread outlives the engine."""

    SEEDS = int(os.environ.get("STRATA_KVPOOL_FUZZ_SEEDS", "24"))
    FIRST = int(os.environ.get("STRATA_KVPOOL_FUZZ_FIRST", "0"))        # (to replay one seed: FIRST=67 SEEDS=1)
    PER_SEED_S = float(os.environ.get("STRATA_KVPOOL_FUZZ_SEED_S", "25"))

    def one(self, seed):
        faulthandler.dump_traceback_later(self.PER_SEED_S + 30, exit=True)
        rng = random.Random(seed)
        slots = rng.choice([2, 2, 3])
        budget = rng.choice([768, 1024, 1536, 2048])
        p_pre = rng.choice([0.0, 0.01, 0.03])
        p_full = rng.choice([0.0, 0.1, 0.3])
        more = ["--fake-seed", str(seed), "--fake-p-preempt", str(p_pre), "--fake-p-full", str(p_full)]
        if rng.random() < 0.5:
            more.append("--fake-slotcache")
        e = self.start(slots=slots, budget=budget, step=0.004, more=more)
        reqs = []
        n_req = rng.randint(4, 9)
        t0 = time.monotonic()
        for i in range(n_req):
            rseed = seed * 100 + i
            n = rng.randint(20, min(budget - 40, 700))
            length = rng.randint(3, 90)
            max_new = rng.randint(2, length + 3)
            r = Req(e, fk.structured(rseed, length, n), max_new, f"s{seed}r{i}")
            r.seed, r.length, r.n = rseed, length, n
            plan = rng.random()
            if plan < 0.15:
                r.cancel_after = rng.randint(1, max(1, max_new))
            elif plan < 0.25:
                r.close_after = rng.randint(1, max(1, max_new))
            elif plan < 0.35:
                r.cancel_at = rng.uniform(0.0, 0.6)          # a cancel from outside, wherever it is then
            reqs.append(r)
            time.sleep(rng.uniform(0, 0.08))
            r.start()
            if getattr(r, "cancel_at", None) is not None:
                threading.Timer(r.cancel_at, r.cancel.set).start()
        stuck = []
        for r in reqs:
            left = self.PER_SEED_S - (time.monotonic() - t0)
            if not r.join(max(0.1, left)):
                stuck.append(r.name)
        if stuck:
            faulthandler.dump_traceback(all_threads=True)
            self.fail(f"seed {seed}: requests that never ended: {stuck}")
        for r in reqs:
            self.assertEqual(r.ends, 1, r.name)
            reply = fk.reply_of(r.seed, r.length)
            self.assertEqual(r.tokens, reply[:len(r.tokens)], f"seed {seed} {r.name}: not a prefix of its reply")
            if r.outcome == "completed":
                self.assertTrue(len(r.tokens) == r.max_new or (r.tokens and r.tokens[-1] == fk.EOS),
                                f"seed {seed} {r.name}: completed early ({len(r.tokens)} of {r.max_new})")
            elif r.outcome == "error":
                # only the pool's own refusals of a request that alone cannot fit are allowed - and (finding F14) a
                # refusal that came in just as the request was cancelled: it ends as that ValueError, not as cancelled
                need = r.n + r.max_new + 2 * 64 + 16
                self.assertTrue(isinstance(r.exc, ValueError) and "kvpool" in str(r.exc)
                                and (need > budget or r.cancel.is_set()),
                                f"seed {seed} {r.name}: {type(r.exc).__name__}: {r.exc}")
            else:
                self.assertIn(r.outcome, ("cancelled", "closed"))
        self.assert_clean_slots(grace=5.0)
        self.assertEqual(self.violations(), [], f"seed {seed}")
        self.assertEqual(getattr(e, "stale_frames", 0), 0, f"seed {seed}: frames for a slot nobody held")
        ev = self.events()
        stats = {"preempt": sum(l.startswith("PREEMPT") for l in ev), "full": sum(l.startswith("ERRFULL") for l in ev),
                 "bfree": sum(l.startswith("BFREE") for l in ev), "cancelled": sum(r.outcome in ("cancelled", "closed") for r in reqs),
                 "wall_s": round(time.monotonic() - t0, 2)}
        return stats

    def test_random_sequences(self):
        total = {"preempt": 0, "full": 0, "bfree": 0, "cancelled": 0}
        worst = 0.0
        for seed in range(self.FIRST, self.FIRST + self.SEEDS):
            with self.subTest(seed=seed):
                try:
                    stats = self.one(seed)
                finally:
                    if self.engine:
                        self.engine.unload()
                        self.engine = None
                    if self.popen:
                        self.popen.stop()
                        self.popen = None
                    self.assert_no_leaked_threads()
                    if self.tmp:
                        self.tmp.cleanup()
                        self.tmp = None
                for k in total:
                    total[k] += stats[k]
                worst = max(worst, stats["wall_s"])
        print(f"\n[fuzz] {self.SEEDS} seeds: {total}, slowest seed {worst} s", flush=True)
        self.assertGreater(total["preempt"], 0, "no preemption was exercised")
        self.assertGreater(total["full"], 0, "no pool-full admission was exercised")
        self.assertGreater(total["cancelled"], 0, "no cancellation was exercised")


if __name__ == "__main__":
    unittest.main()
