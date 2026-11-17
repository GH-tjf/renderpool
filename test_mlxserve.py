#!/usr/bin/env python3
"""Video clips on mlx-serve through RenderPool. Fake mlx-serve on loopback; no real engine is touched.

Run:  python3 -m unittest -v test_mlxserve   (from this folder)
"""
import json
import os
import shutil
import stat
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import test_renderpool as trp
from engines import BoxSaysDown, EngineDown, EngineTimeout
from engines.mlxserve import MlxServeEngine

CLIP = "vendor/MiniMax-H3-Test"
CHAT = "vendor/gemma-chat"
CLEARED = trp.TEST_CLEARED + [{"file": CLIP, "kind": "video", "label": "clip", "license": "MIT (test fixture)"}]


class FakeMlx(object):
    """GET /v1/models; POST /v1/unload-model, /v1/load-model, /v1/video/generations."""

    def __init__(self, delay=0.0):
        self.delay = delay
        self.known = [CLIP, CHAT, "vendor/other-chat"]
        self.caps = {CLIP: ["video"], CHAT: ["chat"], "vendor/other-chat": ["chat"]}
        self.loaded = {CHAT}
        self.calls = []
        self.oom = 0              # answer this many clips with 503 out of memory first
        self.lock = threading.Lock()
        self.httpd = None
        self.resident_during = None
        self.on_clip = None

    def start(self):
        fake = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def _send(self, status, obj):
                b = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                with fake.lock:
                    data = [{"id": m, "loaded": m in fake.loaded, "capabilities": fake.caps[m]} for m in fake.known]
                self._send(200, {"object": "list", "data": data})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fake.lock:
                    fake.calls.append((self.path, body.get("model"), time.time()))
                if self.path == "/v1/unload-model":
                    with fake.lock:
                        fake.loaded.discard(body["model"])
                    return self._send(200, {"ok": True})
                if self.path == "/v1/load-model":
                    with fake.lock:
                        fake.loaded.add(body["model"])
                    return self._send(200, {"ok": True})
                if self.path == "/v1/video/generations":
                    with fake.lock:
                        fake.resident_during = set(fake.loaded)
                        oom = fake.oom > 0
                        fake.oom -= 1 if oom else 0
                    if fake.on_clip:
                        fake.on_clip()
                    if oom:
                        return self._send(503, {"error": "out_of_memory: not enough memory"})
                    t0 = time.time()
                    time.sleep(fake.delay)
                    return self._send(200, {"data": [{"b64_json": "QUJD"}], "t0": t0, "t1": time.time(),
                                            "prompt": body.get("prompt")})
                self._send(404, {"error": "no route"})

        class Quiet(ThreadingHTTPServer):
            def handle_error(self, request, client_address):
                pass

        self.httpd = Quiet(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def stop(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()

    @property
    def url(self):
        return "http://127.0.0.1:%d" % self.httpd.server_address[1]

    def paths(self):
        with self.lock:
            return [c[0] for c in self.calls]


def clip_body(prompt="a clip"):
    return json.dumps({"model": CLIP, "prompt": prompt, "width": 64, "height": 64, "num_frames": 9}).encode()


class TestEngine(unittest.TestCase):
    def setUp(self):
        self.fake = FakeMlx().start()
        self.tmp = tempfile.mkdtemp(prefix="mlx-test-")
        self.eng = MlxServeEngine(self.fake.url, {"name": "ai"})

    def tearDown(self):
        self.fake.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def script(self, body):
        p = os.path.join(self.tmp, "mutex.sh")
        with open(p, "w") as f:
            f.write("#!/bin/sh\n" + body + "\n")
        os.chmod(p, stat.S_IRWXU)
        return p

    def test_up_and_video_models_only(self):
        self.assertTrue(self.eng.is_up(2))
        self.assertEqual(self.eng.list_models(), {CLIP})
        dead = MlxServeEngine("http://127.0.0.1:%d" % trp.free_port(), {"name": "d"})
        self.assertFalse(dead.is_up(1))
        self.assertIsNone(dead.list_models())

    def test_clip_evicts_then_restores(self):
        st, ctype, raw = self.eng.run("video", clip_body(), 30)
        self.assertEqual(st, 200)
        self.assertIn("json", ctype)
        self.assertEqual(json.loads(raw)["data"][0]["b64_json"], "QUJD")
        self.assertEqual(self.fake.resident_during, {CLIP})       # the chat model was out during the clip
        self.assertEqual(self.fake.loaded, {CHAT})                # and back afterward; the clip model unloaded

    def test_picture_endpoint_refused(self):
        self.assertEqual(self.eng.run("txt2img", clip_body(), 5)[0], 404)
        self.assertEqual(self.fake.paths(), [])

    def test_engine_error_passed_through(self):
        self.fake.oom = 5                                         # more than the retries
        st, _, raw = self.eng.run("video", clip_body(), 30)
        self.assertEqual(st, 503)
        self.assertIn(b"memory", raw)
        self.assertEqual(self.fake.loaded, {CHAT})                # restored even on failure

    def test_out_of_memory_retried(self):
        import engines.mlxserve_job as job
        old = job.OOM_WAIT_S
        self.addCleanup(setattr, job, "OOM_WAIT_S", old)
        self.fake.oom = 1
        # the job runs in a child process: shorten its wait through a tiny wrapper module path
        wrapper = os.path.join(self.tmp, "fastjob.py")
        with open(wrapper, "w") as f:
            f.write("import sys\nsys.path.insert(0, %r)\nimport mlxserve_job as j\nj.OOM_WAIT_S = 0\n"
                    "sys.exit(j.main(sys.argv))\n" % os.path.dirname(job.__file__))
        import engines.mlxserve as em
        self.addCleanup(setattr, em, "JOB", em.JOB)
        em.JOB = wrapper
        st, _, _ = self.eng.run("video", clip_body(), 30)
        self.assertEqual(st, 200)
        self.assertEqual(self.fake.paths().count("/v1/video/generations"), 2)

    def test_down_and_timeout(self):
        dead = MlxServeEngine("http://127.0.0.1:%d" % trp.free_port(), {"name": "d"})
        with self.assertRaises(EngineDown):
            dead.run("video", clip_body(), 5)
        self.fake.delay = 3
        with self.assertRaises(EngineTimeout):
            self.eng.run("video", clip_body(), 0.5)
        self.fake.delay = 0
        self.assertEqual(self.fake.loaded, {CHAT})                # restored after a timeout too

    def test_lock_held_reads_down_and_requeues(self):
        self.eng.mutex = self.script('case "$1" in status) exit 1;; run) exit 75;; esac')
        self.assertFalse(self.eng.is_up(2))
        with self.assertRaises(BoxSaysDown):
            self.eng.run("video", clip_body(), 5)
        self.assertNotIn("/v1/video/generations", self.fake.paths())

    def test_lock_wraps_the_clip(self):
        # a minimal lock: "status" reads a flag file, "run" holds the flag while the job runs
        flag = os.path.join(self.tmp, "held")
        self.eng.mutex = self.script(
            'case "$1" in\n'
            '  status) [ -e %s ] && exit 1; exit 0;;\n'
            '  run) shift; while [ "$1" != "--" ]; do shift; done; shift\n'
            '       touch %s; "$@"; rc=$?; rm -f %s; exit $rc;;\n'
            'esac' % (flag, flag, flag))
        seen = {}

        def during():
            other = MlxServeEngine(self.fake.url, {"name": "x"})
            other.mutex = self.eng.mutex
            seen["free"] = other.lock_free()
        self.fake.on_clip = during
        st, _, _ = self.eng.run("video", clip_body(), 30)
        self.assertEqual(st, 200)
        self.assertIs(seen["free"], False)                        # held while the clip ran
        self.assertTrue(self.eng.lock_free())                     # released afterward


class TestBrokerRouting(trp.Base):
    def setUp(self):
        super().setUp()
        self.mlx = FakeMlx(delay=1.0).start()
        self.addCleanup(self.mlx.stop)

    def ai_box(self, machine="m1"):
        return {"name": "ai", "where": "local", "engine": "mlxserve", "app": "other", "os": "macos",
                "abilities": ["video"], "pools": {"image": False, "video": True},
                "local_port": trp.free_port(), "machine": machine}

    def start(self, dt_machine="m1", extra=()):
        dt = self.fake(delay=0.2)
        boxes = [{"name": "dt", "url": dt.url, "machine": dt_machine}, self.ai_box()] + list(extra)
        b = self.broker(boxes, cleared_models=CLEARED, mlxserve_url=self.mlx.url, mlxserve_lock="")
        self.wait_until(lambda: all(x.up and x.models is not None for x in b.boxes), what="boxes up")
        return b, dt

    def clip(self, prompt="c1", model=CLIP, timeout=30):
        req = urllib.request.Request(self.base + "/v1/video/generations",
                                     data=json.dumps({"model": model, "prompt": prompt}).encode(),
                                     headers={"Content-Type": "application/json", "X-RenderPool-Label": prompt})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read(), r.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers

    def test_clip_runs_through_renderpool(self):
        self.start()
        st, raw, h = self.clip()
        self.assertEqual(st, 200, raw)
        self.assertEqual(h["X-RenderPool-Backend"], "ai")
        self.assertEqual(json.loads(raw)["data"][0]["b64_json"], "QUJD")

    def test_same_machine_never_runs_two_jobs(self):
        b, dt = self.start()
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("clip", self.clip()), daemon=True)
        t.start()
        self.wait_until(lambda: b.box("ai").current is not None, what="clip running")
        self.assertIn("waiting", b.box("dt").state_text(b))
        st, _ = self.post("pic")                                  # a picture must wait for the clip
        self.assertEqual(st, 200)
        t.join(10)
        clip = json.loads(out["clip"][1])
        self.assertGreaterEqual(dt.calls[0]["t0"], clip["t1"])

    def test_other_machine_still_works_during_a_clip(self):
        other = self.fake(delay=0.1)
        b, dt = self.start(extra=[{"name": "laptop", "url": other.url}])
        t = threading.Thread(target=self.clip, daemon=True)
        t.start()
        self.wait_until(lambda: b.box("ai").current is not None, what="clip running")
        st, raw, h = self.post_full("pic")
        self.assertEqual(st, 200)
        self.assertEqual(h["X-RenderPool-Backend"], "laptop")
        self.assertIsNotNone(b.box("ai").current)                 # the clip was still running
        t.join(10)

    def test_no_machine_means_no_coupling(self):
        b, dt = self.start(dt_machine="")
        t = threading.Thread(target=self.clip, daemon=True)
        t.start()
        self.wait_until(lambda: b.box("ai").current is not None, what="clip running")
        st, raw, h = self.post_full("pic")
        self.assertEqual((st, h["X-RenderPool-Backend"]), (200, "dt"))
        t.join(10)

    def test_endpoints_never_cross(self):
        self.start()
        st, raw, _ = self.clip(model="m1.ckpt")                   # a picture model on the clip path
        self.assertEqual(st, 422, raw)
        st, raw = self.post("x", model=CLIP)                      # the clip model on the picture path
        self.assertEqual(st, 422, raw)

    def test_page_edit_keeps_machine(self):
        b, dt = self.start()
        rec = dict(b.box("dt").rec)
        rec.pop("machine")
        rec["note"] = "edited"
        st, j = self.ctl("box-edit", **rec)
        self.assertEqual(st, 200, j)
        self.assertEqual(b.box("dt").rec["machine"], "m1")
        st, j = self.ctl("box-edit", **dict(rec, machine=""))     # an explicit empty clears it
        self.assertEqual(st, 200, j)
        self.assertEqual(b.box("dt").rec["machine"], "")

    def test_bad_machine_refused(self):
        b, dt = self.start()
        st, j = self.ctl("box-edit", **dict(b.box("dt").rec, machine="no spaces!"))
        self.assertEqual(st, 400)


if __name__ == "__main__":
    unittest.main()
