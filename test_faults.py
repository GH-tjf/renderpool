#!/usr/bin/env python3
"""Fault tests for renderpool.py: each breaks one thing on a copy and checks that every job ends exactly once,
no caller is left waiting, and no box stays stuck. Standard library only; fake boxes on ephemeral loopback ports.

Run:  python3 -m unittest -v test_faults.py   (from this folder)
"""
import errno
import glob
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import renderpool  # noqa: E402
import test_renderpool as T  # noqa: E402
from engines import comfyui  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


class ShiftedTime(object):
    """The time module with its wall clock moved by `by` seconds; every other clock is untouched."""

    def __init__(self, by):
        self.by = by

    def __getattr__(self, name):
        return getattr(time, name)

    def time(self):
        return time.time() + self.by


class CutReply(object):
    """A box that is healthy, but whose error reply to a job stops short of its Content-Length."""

    def __init__(self):
        self.draws = 0
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(20)
        self.url = "http://127.0.0.1:%d" % self.sock.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            d = c.recv(65536)
            if d.startswith(b"POST"):
                self.draws += 1
                c.sendall(b"HTTP/1.0 500 x\r\nContent-Length: 500\r\n\r\nabc")
            else:
                body = b'[{"filename":"/m/m1.ckpt"}]' if b"sd-models" in d else b"{}"
                c.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            c.close()


class Comfy(object):
    """A fake ComfyUI with a job list: `forget()` = it restarted, `fail_polls` = that many /history polls are cut."""

    def __init__(self, delay=0.3):
        self.delay, self.fail_polls, self.prompts, self.done_at = delay, 0, 0, {}
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj, raw=None, code=200):
                b = raw if raw is not None else json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                p = self.path
                if p == "/system_stats":
                    return self._send({})
                if p == "/object_info/UNETLoader":
                    return self._send({"UNETLoader": {"input": {"required": {"unet_name": [["k.safetensors"]]}}}})
                if p.startswith("/object_info/"):
                    return self._send({})
                if p == "/queue":
                    return self._send({"queue_running": [[0, pid, {}, {}, []] for pid, t in list(fake.done_at.items())
                                                         if time.monotonic() < t], "queue_pending": []})
                if p.startswith("/history/"):
                    if fake.fail_polls > 0:
                        fake.fail_polls -= 1
                        self.close_connection = True      # no reply at all
                        return None
                    pid = p.rsplit("/", 1)[1]
                    if time.monotonic() < fake.done_at.get(pid, float("inf")):
                        return self._send({})
                    return self._send({pid: {"status": {"status_str": "success", "completed": True}, "outputs": {
                        "9": {"images": [{"filename": "i.png", "subfolder": "", "type": "output"}]}}}})
                if p.startswith("/view?"):
                    return self._send(None, raw=T.tiny_png())
                return self._send({}, code=404)

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/prompt":
                    fake.prompts += 1
                    pid = "p%d" % fake.prompts
                    fake.done_at[pid] = time.monotonic() + fake.delay
                    return self._send({"prompt_id": pid})
                return self._send({})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def forget(self):
        self.done_at.clear()

    def stop(self):
        self.srv.shutdown()
        self.srv.server_close()


class Base(T.Base):
    def setUp(self):
        super().setUp()
        self.mark = "mark-" + uuid.uuid4().hex[:12]
        self._hook, threading.excepthook = threading.excepthook, lambda a: None   # a dead job thread is the fault itself
        self.addCleanup(self.restore)

    def restore(self):
        threading.excepthook = self._hook
        renderpool.time = comfyui.time = time

    def one_box(self, delay=0.0, port=0, **kw):
        f = self.fake(delay, port)
        return f, self.broker([{"name": "x", "url": f.url, "models": ["m1.ckpt"]}], **kw)

    def send(self, label, headers=None, **kw):
        h = {"X-RenderPool-Label": label, "X-RenderPool-Source": self.mark}
        h.update(headers or {})
        return self.post_bg(label, headers=h, **kw)

    def answered(self, h, within=5):
        """-> the caller's (status, body); fails when it is still waiting after `within` seconds."""
        h["thread"].join(within)
        self.assertFalse(h["thread"].is_alive(), "the caller is still waiting after %s s" % within)
        self.assertIn("result", h, "the caller's connection was cut with no answer")
        return h["result"]

    def rows(self, label):
        """-> the states of every job with this label: one terminal state = the job ended exactly once."""
        b = self.brokers[-1]
        with b.lock:
            return [r[0] for r in b.db.execute("SELECT state FROM items WHERE label=?", (label,))]

    def works_again(self, within=5):
        st, _ = self.answered(self.send("next"), within)
        self.assertEqual(st, 200)
        self.assertIsNone(self.brokers[-1].boxes[0].current)

    def fault_text(self):
        p = os.path.join(os.path.dirname(self.brokers[-1].cfg["db_path"]), "faults.log")
        self.assertTrue(os.path.isfile(p), "no fault log was written")
        with open(p) as f:
            return f.read()


class TestJobErrors(Base):
    """R1: any unexpected error in a job's thread."""

    def test_a_body_the_engine_trips_over(self):
        f, b = self.one_box()
        st, body = self.answered(self.send("a", extra={"continue_from": {"data": "AAAA"}}))
        self.assertEqual(st, 500, body)
        self.assertEqual(self.rows("a"), ["failed"])
        self.works_again()
        self.assertEqual(f.prompts(), ["next"])
        log = self.fault_text()
        self.assertIn("KeyError", log)
        self.assertNotIn(self.mark, log)

    def test_a_cut_error_reply(self):
        s = CutReply()
        self.addCleanup(s.sock.close)
        b = self.broker([{"name": "x", "url": s.url}])
        self.assertEqual(self.answered(self.send("a"))[0], 500)
        self.assertEqual(self.rows("a"), ["failed"])
        self.assertEqual(s.draws, 1)
        self.assertIsNone(b.boxes[0].current)
        self.assertEqual(self.answered(self.send("b"))[0], 500)      # the box takes the next job

    def test_an_engine_that_raises_anything_or_returns_rubbish(self):
        f, b = self.one_box()
        real = b.boxes[0].engine.run

        def rubbish(kind):
            def run(endpoint, body, timeout):
                b.boxes[0].engine.run = real
                if isinstance(kind, BaseException):
                    raise kind
                return kind
            return run
        for i, kind in enumerate((MemoryError(), SystemExit(3), None, (200, "application/json"))):
            b.boxes[0].engine.run = rubbish(kind)
            self.assertEqual(self.answered(self.send("e%d" % i))[0], 500, repr(kind))
            self.assertEqual(self.rows("e%d" % i), ["failed"])
        self.works_again()

    def test_an_error_after_the_drawing_still_ends_the_job(self):
        f, b = self.one_box(0.2)
        real, n = b._finish, []

        def finish(*a, **k):
            n.append(1)
            if len(n) == 1:
                raise KeyError("no such thing")
            return real(*a, **k)
        b._finish = finish
        self.assertEqual(self.answered(self.send("a"))[0], 500)
        self.assertEqual(self.rows("a"), ["failed"])
        self.works_again()
        self.assertEqual(f.prompts(), ["a", "next"])

    def test_a_stopped_job_is_canceled_whatever_the_engine_raises(self):
        f, b = self.one_box()
        go = threading.Event()
        eng = b.boxes[0].engine
        real = eng.run

        def run(*a):
            go.wait(10)
            raise KeyError("x")
        eng.run, eng.interrupt = run, lambda: True
        h = self.send("a")
        self.wait_until(lambda: self.item("a")["state"] == "running")
        self.assertEqual(self.ctl("cancel", item=self.item_id("a"))[0], 200)
        go.set()
        self.assertEqual(self.answered(h)[0], 409)
        self.assertEqual(self.rows("a"), ["canceled"])
        eng.run = real
        self.works_again()

    def test_a_job_thread_that_cannot_start_goes_back_to_the_queue(self):
        f, b = self.one_box()
        fails = [2]

        class NoThread(threading.Thread):
            def start(self):
                if getattr(self._target, "__name__", "") == "_run" and fails[0]:
                    fails[0] -= 1
                    raise RuntimeError("can't start new thread")
                return super().start()
        real = renderpool.threading.Thread
        renderpool.threading.Thread = NoThread
        try:
            st = self.answered(self.send("a"), 6)[0]
        finally:
            renderpool.threading.Thread = real
        self.assertEqual(st, 200)
        self.assertEqual((self.rows("a"), f.prompts(), self.item("a")["attempts"]), (["done"], ["a"], 1))


class TestDatabaseFaults(Base):
    """R2: the database cannot be written."""

    def limit(self, b, pages):
        with b.lock:
            b.db.execute("PRAGMA max_page_count=%d" % pages)

    def test_a_full_database_at_the_end_of_a_job(self):
        f, b = self.one_box(0.5)
        f.images = ["A" * 1000000]                       # a kept reply that needs new pages
        key = {"X-RenderPool-Key": self.mark}
        h = self.send("a", headers=key)
        self.wait_until(lambda: self.item("a")["state"] == "running")
        self.limit(b, 1)                                 # SQLite's own "database or disk is full"
        st, body = self.answered(h)
        self.assertEqual((st, len(json.loads(body)["images"][0])), (200, 1000000))
        self.assertIsNone(b.boxes[0].current)
        again = self.answered(self.send("a", headers=key))       # a resend while it is still full
        self.assertEqual((again[0], len(again[1])), (200, len(body)))
        self.limit(b, 1000000000)                        # space is back
        self.wait_until(lambda: self.rows("a") == ["done"], what="the job's end to be saved")
        self.assertEqual(self.answered(self.send("a", headers=key))[1], body)
        self.assertEqual(f.prompts(), ["a"])             # drawn once, asked for three times
        self.works_again()
        self.assertIn("full", self.fault_text())

    def test_another_process_holds_the_write_lock(self):
        f, b = self.one_box(0.3)
        h = self.send("a")
        self.wait_until(lambda: self.item("a")["state"] == "running")
        other = sqlite3.connect(b.cfg["db_path"], isolation_level=None)
        self.addCleanup(other.close)
        other.execute("BEGIN IMMEDIATE")
        self.assertEqual(self.answered(h, 12)[0], 200)
        new = self.answered(self.send("b"), 25)          # a new job gets an answer, not a cut connection
        self.assertEqual(new[0], 503)
        other.execute("ROLLBACK")
        self.wait_until(lambda: self.rows("a") == ["done"], 15, "the job's end to be saved")
        self.works_again(15)
        self.assertEqual((f.prompts(), self.rows("b")), (["a", "next"], []))

    def test_a_requeue_that_cannot_be_saved_loses_and_doubles_nothing(self):
        f, b = self.one_box(0.5)
        f.drop = True                                    # the box vanishes mid-job: the job goes back to the queue
        real, stuck = b.db, [True]

        class NoRequeue(object):
            def __getattr__(self, name):
                return getattr(real, name)

            def execute(self, sql, *a):
                if stuck[0] and "state='queued', backend=NULL" in sql:
                    raise sqlite3.OperationalError("disk I/O error")
                return real.execute(sql, *a)
        b.db = NoRequeue()
        h = self.send("a")
        self.wait_until(lambda: len(f.calls) == 1)
        time.sleep(1)
        f.drop = False
        self.assertEqual(self.rows("a"), ["running"])
        stuck[0] = False
        self.assertEqual(self.answered(h, 10)[0], 200)
        self.assertEqual((self.rows("a"), len(f.calls)), (["done"], 2))
        b.db = real

    def test_a_clean_stop_saves_what_was_kept(self):
        f, b = self.one_box(0.5)
        f.images = ["A" * 1000000]
        key = {"X-RenderPool-Key": self.mark}
        h = self.send("a", headers=key)
        self.wait_until(lambda: self.item("a")["state"] == "running")
        self.limit(b, 1)
        body = self.answered(h)[1]
        self.limit(b, 1000000000)
        b.stop()
        self.broker([{"name": "x", "url": f.url, "models": ["m1.ckpt"]}])
        self.assertEqual(self.rows("a"), ["done"])
        self.assertEqual((self.answered(self.send("a", headers=key))[1], f.prompts()), (body, ["a"]))

    def test_a_damaged_database_at_start_says_so_and_is_left_alone(self):
        os.makedirs(os.path.join(self.tmp, "state"))
        path = os.path.join(self.tmp, "state", "renderpool.db")
        with open(path, "wb") as f:
            f.write(b"not a database " * 500)
        cfg = os.path.join(self.tmp, "c.json")
        with open(cfg, "w") as f:
            json.dump({"port": 0, "db_path": path, "outputs_dir": os.path.join(self.tmp, "o"), "cleared_models": T.TEST_CLEARED,
                       "pool_log_path": os.path.join(self.tmp, "state", "p.log"), "default_model": "m1.ckpt"}, f)
        for _ in range(2):
            p = subprocess.run([sys.executable, os.path.join(HERE, "renderpool.py"), "serve", "--config", cfg],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=20)
            self.assertNotEqual(p.returncode, 0)
        self.assertNotIn(b"Traceback", p.stderr)
        with open(os.path.join(self.tmp, "state", "faults.log")) as f:
            self.assertIn("not a database", f.read())
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"not a database " * 500)


class TestKilled(Base):
    """R3: RenderPool killed with 1 job running, 5 queued with a key and 5 without."""

    def serve(self, cfg, port):
        p = subprocess.Popen([sys.executable, os.path.join(HERE, "renderpool.py"), "serve", "--config", cfg],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: (p.poll() is None and p.kill(), p.wait()))
        self.base = "http://127.0.0.1:%d" % port

        def up():
            try:
                return urllib.request.urlopen(self.base + "/", timeout=1).status == 200
            except OSError:
                return False
        self.wait_until(up, what="RenderPool to answer")
        return p

    def test_kill_9(self):
        f = self.fake(30)                                # still running at the kill, however slow this computer is
        port, cfg = T.free_port(), os.path.join(self.tmp, "c.json")
        with open(cfg, "w") as fh:
            json.dump({"port": port, "db_path": "s/r.db", "outputs_dir": "o", "pool_log_path": "s/p.log",
                       "cleared_models": T.TEST_CLEARED, "default_model": "m1.ckpt", "probe_interval_s": 0.2,
                       "backends": [self.as_box({"name": "x", "url": f.url, "models": ["m1.ckpt"]})]}, fh)
        p = self.serve(cfg, port)
        self.send("run")
        self.wait_until(lambda: self.item("run")["state"] == "running")
        for i in range(5):
            self.send("sync%d" % i)
            self.send("keyed%d" % i, headers={"Prefer": "respond-async", "X-RenderPool-Key": "%s-%d" % (self.mark, i)})
        self.wait_queued(10)
        p.send_signal(signal.SIGKILL)
        p.wait()
        f.delay = 0.2
        self.serve(cfg, port)
        self.wait_until(lambda: not self.state()["queue"] and not self.state()["running"], 15, "the queue to empty")
        self.assertEqual(self.item("run")["state"], "abandoned")
        for i in range(5):
            self.assertEqual(self.item("keyed%d" % i)["state"], "done")
            self.assertEqual(self.item("sync%d" % i)["state"], "abandoned")
        self.assertEqual(sorted(f.prompts()), ["keyed%d" % i for i in range(5)])   # "run" is not sent again


class TestStartWithoutNameLookup(unittest.TestCase):
    """Listening never waits for a lookup of this computer's own name, which can take many seconds."""

    def test_no_lookup(self):
        def lookup(*a):
            raise AssertionError("looked up this computer's name")
        real, socket.getfqdn = socket.getfqdn, lookup
        try:
            for ip in ("127.0.0.1", "::1"):
                renderpool._server_class(ip)((ip, 0), renderpool.Handler).server_close()
        finally:
            socket.getfqdn = real


class TestSilentBox(Base):
    """R4: the box keeps the connection open and says nothing until long after the time limit."""

    def test_the_time_limit_ends_the_job_and_a_late_reply_is_ignored(self):
        f, b = self.one_box(2.5, run_timeout_s={"image": 1, "video": 1})
        self.assertEqual(self.answered(self.send("a"), 4)[0], 504)
        self.assertIsNone(b.boxes[0].current)
        self.wait_until(lambda: len(f.calls) == 1)       # the late reply
        time.sleep(0.3)
        self.assertEqual((self.rows("a"), f.prompts()), (["failed"], ["a"]))


class TestComfyRestart(Base):
    """R5: ComfyUI restarts, or misses one poll."""

    def setUp(self):
        super().setUp()
        self._poll, comfyui.POLL_S = comfyui.POLL_S, 0.05
        self.c = Comfy()

    def tearDown(self):
        super().tearDown()
        comfyui.POLL_S = self._poll
        self.c.stop()

    def comfy_broker(self, limit=6):
        rec = {"name": "c", "where": "local", "engine": "comfyui", "app": "other", "os": "linux", "abilities": ["image"],
               "local_port": self.c.port, "pools": {"image": True, "video": False}}
        return self.broker([rec], default_model="k.safetensors", run_timeout_s={"image": limit, "video": limit},
                           cleared_models=[{"file": "k.safetensors", "kind": "image", "license": "MIT (test fixture)"}])

    def test_missed_polls_draw_nothing_twice(self):
        self.comfy_broker()
        self.c.delay = 0.6
        h = self.send("a", model="k.safetensors")
        self.wait_until(lambda: self.c.prompts == 1)
        self.c.fail_polls = 2
        self.assertEqual(self.answered(h)[0], 200)
        self.assertEqual((self.c.prompts, self.rows("a")), (1, ["done"]))

    def test_a_forgotten_job_is_queued_again_once(self):
        self.comfy_broker()
        self.c.delay = 30
        h = self.send("a", model="k.safetensors")
        self.wait_until(lambda: self.c.prompts == 1)
        self.c.delay = 0.2
        self.c.forget()
        self.assertEqual(self.answered(h, 5)[0], 200)
        self.assertEqual((self.c.prompts, self.rows("a")), (2, ["done"]))

    def test_the_clock_going_forward_does_not_end_a_drawing(self):
        self.comfy_broker(limit=30)
        self.c.delay = 0.6
        h = self.send("a", model="k.safetensors")
        self.wait_until(lambda: self.c.prompts == 1)
        comfyui.time = ShiftedTime(3600)
        self.assertEqual(self.answered(h)[0], 200)
        self.assertEqual(self.c.prompts, 1)


class TestNoPorts(Base):
    """R6: this machine has no free outgoing port, so every call to a healthy box fails with errno 49."""

    def test_jobs_wait_and_the_box_comes_back_at_once(self):
        f, b = self.one_box(down_retry_s=30, inventory_refresh_s=300)
        real, out = socket.create_connection, [True]

        def connect(addr, *a, **k):
            if out[0]:
                raise OSError(errno.EADDRNOTAVAIL, "Can't assign requested address")
            return real(addr, *a, **k)
        box = b.boxes[0]
        run = box.engine.run

        def broken_run(*a):                              # only RenderPool's own calls lose their port, not the caller's
            socket.create_connection = connect
            box.engine.run = run
            return run(*a)
        box.engine.run = broken_run
        h = self.send("a")
        self.addCleanup(setattr, socket, "create_connection", real)
        self.wait_until(lambda: socket.create_connection is connect)
        time.sleep(1.5)
        self.assertTrue(h["thread"].is_alive(), "the job failed while there were no ports")
        out[0] = False
        socket.create_connection = real
        self.assertEqual(self.answered(h, 5)[0], 200)
        self.assertEqual((self.rows("a"), f.prompts(), self.item("a")["attempts"]), (["done"], ["a"], 1))

    def test_no_ports_never_relaunches_an_app(self):
        f, b = self.one_box(probe_interval_s=0.1, down_retry_s=0.1)
        b.boxes[0].rec["app"] = "drawthings"
        self.sh.handlers.update({"app_running": (1, ""), "relaunch": (0, ""), "models": (0, "m1.ckpt\n")})
        real = socket.create_connection

        def connect(addr, *a, **k):
            raise OSError(errno.EADDRNOTAVAIL, "Can't assign requested address")
        self.addCleanup(setattr, socket, "create_connection", real)
        socket.create_connection = connect
        time.sleep(1)
        socket.create_connection = real
        self.assertEqual(self.sh.count("x", "relaunch"), 0)


class TestClock(Base):
    """R7: the wall clock jumps an hour."""

    def test_back_while_a_box_is_down(self):
        port = T.free_port()
        f, b = self.one_box(port=port)
        f.stop()
        self.wait_until(lambda: not b.boxes[0].up)
        renderpool.time = ShiftedTime(-3600)
        self.fake(port=port)
        self.wait_until(lambda: b.boxes[0].up, 5, "the box to be seen up again")
        self.works_again()

    def test_a_kept_reply_survives_both_jumps(self):
        for by in (3600, -3600):
            f, b = self.one_box()
            key = {"X-RenderPool-Key": "%s%d" % (self.mark, by)}
            first = self.answered(self.send("a", headers=key))
            renderpool.time = ShiftedTime(by)
            time.sleep(1)
            again = self.answered(self.send("a", headers=key))
            self.assertEqual((again, f.prompts()), (first, ["a"]), "clock moved %d s" % by)
            renderpool.time = time
            time.sleep(1)                                # and back again: still kept, still drawn once
            self.assertEqual((self.answered(self.send("a", headers=key)), f.prompts()), (first, ["a"]))
            self.brokers.pop().stop()
            os.remove(b.cfg["db_path"])


class TestHungBox(Base):
    """R8: one box's ssh hangs; the others are still checked on time."""

    def test_a_hung_command_does_not_hold_up_the_other_boxes(self):
        fa, fb = self.fake(), self.fake()
        go, slow = threading.Event(), []

        def models(argv):
            if slow:
                slow.append(1)
                go.wait(20)
            return 0, "m1.ckpt\n"
        self.sh.handlers["models"] = models
        b = self.broker([{"name": "hung", "url": fa.url, "app": "drawthings"},
                         {"name": "b", "url": fb.url, "models": ["m1.ckpt"]}])
        self.addCleanup(go.set)
        slow.append(0)
        self.ctl("refresh-models")
        self.wait_until(lambda: len(slow) > 1)
        fb.stop()
        self.wait_until(lambda: not b.box("b").up, 3, "the other box to be seen down")
        self.assertEqual(len(slow), 2)                   # and the hung box is not asked again while it hangs


class TestFaultLog(Base):
    def test_it_stays_small_and_never_repeats_a_message(self):
        f, b = self.one_box()
        secret = "private words " + self.mark
        for i in range(6000):
            b.fault("test %d" % i, ValueError(secret))
        for i in range(500):
            b.fault("same", OSError(errno.ENOSPC, "No space left on device", "/private/" + secret))
        files = glob.glob(os.path.join(os.path.dirname(b.cfg["db_path"]), "faults.log*"))
        self.assertLessEqual(sum(os.path.getsize(p) for p in files), 2 * renderpool.FAULT_LOG_MAX + 1000)
        text = ""
        for p in files:
            with open(p) as fh:
                text += fh.read()
        self.assertNotIn("private", text)
        self.assertIn("ValueError", text)
        self.assertEqual(text.count("\tsame\t"), 1)      # the same fault again within a minute is one line
        self.assertIn("ENOSPC", text)


if __name__ == "__main__":
    unittest.main()
