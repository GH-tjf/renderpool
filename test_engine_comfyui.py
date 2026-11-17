#!/usr/bin/env python3
"""The ComfyUI engine against a fake ComfyUI server. Nothing here contacts a real engine.

Run:  python3 -m unittest -v test_engine_comfyui
"""
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import boxes  # noqa: E402
from engines import ENGINES, EngineDown, EngineTimeout, endpoints_of  # noqa: E402
from engines import comfyui  # noqa: E402
from test_renderpool import free_port  # noqa: E402

FF = comfyui.find_ffmpeg()
W, H, N = 64, 48, 12
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
WAV = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + b"\x00" * 24


def make_mp4():
    d = tempfile.mkdtemp()
    try:
        out = os.path.join(d, "c.mp4")
        subprocess.run([FF, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=%dx%d:rate=24" % (W, H),
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100", "-frames:v", str(N),
                        "-t", "0.5", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", "-shortest", "-y", out],
                       check=True, stdin=subprocess.DEVNULL)
        with open(out, "rb") as f:
            return f.read()
    finally:
        shutil.rmtree(d, ignore_errors=True)


class FakeComfy(object):
    def __init__(self, mp4, delay=0.0, fail=None, ref_node=True):
        self.mp4, self.delay, self.fail, self.ref_node = mp4, delay, fail, ref_node
        self.uploads, self.prompts, self.freed, self.interrupted = [], [], 0, 0
        self.done_at = {}
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj=None, raw=None, ctype="application/json"):
                b = raw if raw is not None else json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                p = self.path
                if p == "/system_stats":
                    return self._send(200, {"system": {}})
                if p == "/object_info/" + comfyui.REF_NODE:
                    return self._send(200, {comfyui.REF_NODE: {}} if fake.ref_node else {})
                if p == "/object_info/UnetLoaderGGUF":
                    return self._send(200, {"UnetLoaderGGUF": {"input": {"required": {"unet_name": [["a.gguf", "b.gguf"]]}}}})
                if p.startswith("/history/"):
                    pid = p.rsplit("/", 1)[1]
                    if time.time() < fake.done_at.get(pid, 0):
                        return self._send(200, {})
                    if fake.fail:
                        st = {"status_str": "error", "completed": False,
                              "messages": [["execution_error", {"node_type": "X", "exception_message": fake.fail}]]}
                        return self._send(200, {pid: {"status": st, "outputs": {}}})
                    return self._send(200, {pid: {"status": {"status_str": "success", "completed": True},
                                                  "outputs": {"19": {"images": [{"filename": "c_00001_.mp4",
                                                                                 "subfolder": "renderpool", "type": "output"}]}}}})
                if p.startswith("/view?"):
                    return self._send(200, raw=fake.mp4, ctype="video/mp4")
                self._send(404, {"error": "no"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n)
                if self.path == "/upload/image":
                    name = body.split(b'filename="', 1)[1].split(b'"', 1)[0].decode()
                    fake.uploads.append(name)
                    return self._send(200, {"name": name, "subfolder": "", "type": "input"})
                if self.path == "/prompt":
                    g = json.loads(body)["prompt"]
                    fake.prompts.append(g)
                    pid = "p%d" % len(fake.prompts)
                    fake.done_at[pid] = time.time() + fake.delay
                    return self._send(200, {"prompt_id": pid})
                if self.path == "/free":
                    fake.freed += 1
                    return self._send(200, {})
                if self.path == "/interrupt":
                    fake.interrupted += 1
                    return self._send(200, {})
                self._send(404, {"error": "no"})

        self.srv = ThreadingHTTPServer(("127.0.0.1", free_port()), H)
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def stop(self):
        self.srv.shutdown()
        self.srv.server_close()


def body(**kw):
    d = {"model": "a.gguf", "prompt": "two singers", "width": W, "height": H, "num_frames": N, "seed": 5, "steps": 4,
         "ref_images": [base64.b64encode(PNG).decode()], "ref_audios": [base64.b64encode(WAV).decode()]}
    d.update(kw)
    return json.dumps(d).encode()


@unittest.skipUnless(FF, "ffmpeg not installed")
class TestComfyUIEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mp4 = make_mp4()

    def setUp(self):
        self.fakes = []

    def tearDown(self):
        for f in self.fakes:
            f.stop()

    def fake(self, **kw):
        f = FakeComfy(self.mp4, **kw)
        self.fakes.append(f)
        return f, ENGINES["comfyui"](f.url, {"name": "c"})

    def test_registry_and_endpoints(self):
        self.assertIn("comfyui", ENGINES)
        self.assertEqual(endpoints_of(ENGINES["comfyui"]), ("video",))

    def test_up_down_models(self):
        f, eng = self.fake()
        self.assertTrue(eng.is_up(2.0))
        self.assertEqual(eng.list_models(), {"a.gguf", "b.gguf"})
        dead = ENGINES["comfyui"]("http://127.0.0.1:%d" % free_port(), {"name": "d"})
        self.assertFalse(dead.is_up(1.0))
        self.assertIsNone(dead.list_models())

    def test_without_the_h3_node_it_holds_nothing(self):
        f, eng = self.fake(ref_node=False)
        self.assertEqual(eng.list_models(), set())

    def test_a_clip_comes_back_in_mlx_serve_shape(self):
        f, eng = self.fake()
        st, ctype, raw = eng.run("video", body(), 30)
        self.assertEqual(st, 200, raw[:300])
        d = json.loads(raw)
        self.assertEqual((d["width"], d["height"], d["format"]), (W, H, "rgb24"))
        self.assertEqual(len(base64.b64decode(d["data"])), d["frames"] * W * H * 3)
        self.assertGreaterEqual(d["frames"], N - 1)
        self.assertEqual(d["audio_format"], "pcm_s16le")
        self.assertGreater(len(base64.b64decode(d["audio_data"])), 1000)
        g = f.prompts[0]
        self.assertEqual(g["13"]["inputs"]["steps"], comfyui.RECIPE_STEPS)     # caller's 4 is not used
        self.assertEqual(g["14"]["inputs"]["noise_seed"], 5)
        ref = g["10"]["inputs"]
        self.assertEqual(ref["ref_images.ref_image_0"], ["8", 0])
        self.assertEqual(ref["ref_audios.ref_audio_0"], ["9", 0])
        self.assertTrue(ref["prompt"].startswith("<Picture 1> <Audio 1> two singers"))
        self.assertEqual(sorted(x.rsplit(".", 1)[1] for x in f.uploads), ["png", "wav"])
        self.assertEqual(f.freed, 1)                                            # memory handed back

    def test_tags_already_in_the_prompt_are_not_added_twice(self):
        g = comfyui.build_graph("a.gguf", "<Picture 1> sings <Audio 1>", 64, 64, 9, 1, "i.png", "a.wav")
        self.assertEqual(g["10"]["inputs"]["prompt"], "<Picture 1> sings <Audio 1>")
        g = comfyui.build_graph("a.gguf", "text only", 64, 64, 9, 1)
        self.assertEqual(g["10"]["inputs"]["prompt"], "text only")
        self.assertNotIn("8", g)

    def test_a_failed_clip_is_a_500_with_the_reason_and_memory_is_freed(self):
        f, eng = self.fake(fail="out of memory")
        st, _, raw = eng.run("video", body(), 30)
        self.assertEqual(st, 500)
        self.assertIn("out of memory", json.loads(raw)["error"])
        self.assertEqual(f.freed, 1)

    def test_bad_reference_is_a_400(self):
        f, eng = self.fake()
        st, _, raw = eng.run("video", body(ref_images=[base64.b64encode(b"not a picture").decode()]), 30)
        self.assertEqual(st, 400)
        self.assertEqual(f.prompts, [])

    def test_not_video_is_a_404(self):
        f, eng = self.fake()
        self.assertEqual(eng.run("txt2img", body(), 5)[0], 404)

    def test_timeout_interrupts(self):
        f, eng = self.fake(delay=5.0)
        with self.assertRaises(EngineTimeout):
            eng.run("video", body(), 1.0)
        self.assertEqual(f.interrupted, 1)

    def test_down(self):
        eng = ENGINES["comfyui"]("http://127.0.0.1:%d" % free_port(), {"name": "d"})
        with self.assertRaises(EngineDown):
            eng.run("video", body(), 5)


class TestModelMapIds(unittest.TestCase):
    def rec(self, mm):
        return boxes.normalize({"name": "m", "where": "local", "local_port": 7001, "engine": "comfyui", "app": "other",
                                "abilities": ["video"], "model_map": mm})

    def test_an_org_slash_model_key_is_allowed(self):
        cleared = {"org/Model-8bit": {"equivalents": ["x.gguf"]}}
        self.assertEqual(boxes.validate(self.rec({"org/Model-8bit": "x.gguf"}), ENGINES, cleared), [])

    def test_dotdot_and_deep_paths_are_refused(self):
        for k in ("../x", "a/../b", "a/b/c", "/abs"):
            errs = boxes.validate(self.rec({k: "x.gguf"}), ENGINES)
            self.assertTrue(any("model_map" in e for e in errs), k)
        self.assertTrue(boxes.validate(self.rec({"a": "dir/x.gguf"}), ENGINES))   # values stay plain file names


if __name__ == "__main__":
    unittest.main()
