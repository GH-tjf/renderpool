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
    def __init__(self, mp4, delay=0.0, fail=None, ref_node=True, png_out=False, unets=(), ckpts=()):
        self.mp4, self.delay, self.fail, self.ref_node = mp4, delay, fail, ref_node
        self.png_out, self.unets, self.ckpts = png_out, list(unets), list(ckpts)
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
                if p == "/object_info/CheckpointLoaderSimple" and fake.ckpts:
                    return self._send(200, {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [fake.ckpts]}}}})
                if p == "/object_info/UNETLoader" and fake.unets:
                    return self._send(200, {"UNETLoader": {"input": {"required": {"unet_name": [fake.unets]}}}})
                if p.startswith("/history/") and fake.png_out and not fake.fail \
                        and time.time() >= fake.done_at.get(p.rsplit("/", 1)[1], 0):
                    pid = p.rsplit("/", 1)[1]
                    return self._send(200, {pid: {"status": {"status_str": "success", "completed": True},
                                                  "outputs": {"9": {"images": [{"filename": "i_00001_.png",
                                                                                "subfolder": "renderpool", "type": "output"}]}}}})
                if p.startswith("/view?") and fake.png_out:
                    return self._send(200, raw=PNG, ctype="image/png")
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
        self.assertEqual(endpoints_of(ENGINES["comfyui"]), ("video", "txt2img", "img2img"))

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

    def test_unknown_endpoint_is_a_404(self):
        f, eng = self.fake()
        self.assertEqual(eng.run("upscale", body(), 5)[0], 404)

    def test_full_size_models_are_listed_with_the_ggufs(self):
        f, eng = self.fake(unets=["k.safetensors"])
        self.assertEqual(eng.list_models(), {"a.gguf", "b.gguf", "k.safetensors"})
        f, eng = self.fake(unets=["k.safetensors"], ref_node=False)       # no H3 node: pictures only
        self.assertEqual(eng.list_models(), {"k.safetensors"})

    def test_a_full_size_clip_runs_the_native_recipe_and_keeps_models_loaded(self):
        f, eng = self.fake()
        st, _, raw = eng.run("video", body(model="h3.safetensors", num_frames=30, width=100, height=70), 30)
        self.assertEqual(st, 200, raw[:300])
        g = f.prompts[0]
        self.assertEqual(g["1"]["class_type"], "UNETLoader")
        self.assertEqual(g["1"]["inputs"]["unet_name"], "h3.safetensors")
        self.assertEqual(g["2"]["inputs"]["lora_name"], comfyui.NATIVE_H3_LORA)
        self.assertEqual(g["5"]["inputs"]["clip_name"], comfyui.NATIVE_H3_CLIP)
        self.assertEqual(g["13"]["inputs"]["steps"], comfyui.NATIVE_H3_STEPS)
        ref = g["10"]["inputs"]
        self.assertEqual(ref["length"] % 17, 5)
        self.assertGreaterEqual(ref["length"], 30)
        self.assertEqual((ref["width"] % 32, ref["height"] % 32), (0, 0))
        self.assertEqual(ref["ref_audios.ref_audio_0"], ["9", 0])
        self.assertEqual(f.freed, 0)                                            # stays loaded

    def test_txt2img_answers_in_a1111_shape(self):
        f, eng = self.fake(png_out=True)
        b = json.dumps({"model": "k.safetensors", "prompt": "a barn", "width": 1000, "height": 600,
                        "steps": 6, "seed": 9}).encode()
        st, _, raw = eng.run("txt2img", b, 30)
        self.assertEqual(st, 200, raw[:300])
        d = json.loads(raw)
        self.assertEqual(base64.b64decode(d["images"][0]), PNG)
        g = f.prompts[0]
        self.assertEqual(g["6"]["class_type"], "EmptyFlux2LatentImage")
        self.assertEqual((g["6"]["inputs"]["width"], g["6"]["inputs"]["height"]), (992, 608))
        k = g["7"]["inputs"]
        self.assertEqual((k["steps"], k["seed"], k["cfg"], k["denoise"]), (6, 9, 1.0, 1.0))
        self.assertEqual(k["positive"], ["4", 0])
        self.assertEqual(f.uploads, [])
        self.assertEqual(f.freed, 0)

    def test_img2img_uses_the_start_picture_and_references(self):
        f, eng = self.fake(png_out=True)
        p = base64.b64encode(PNG).decode()
        b = json.dumps({"model": "k.safetensors", "prompt": "x", "width": 64, "height": 64, "seed": 1,
                        "init_images": [p, p], "moodboard_images": [p], "denoising_strength": 0.6}).encode()
        st, _, raw = eng.run("img2img", b, 30)
        self.assertEqual(st, 200, raw[:300])
        g = f.prompts[0]
        self.assertEqual(g["6"]["class_type"], "VAEEncode")                  # start picture, not empty latent
        self.assertEqual(g["7"]["inputs"]["denoise"], 0.6)
        self.assertEqual(g["7"]["inputs"]["steps"], comfyui.IMAGE_STEPS)
        self.assertEqual(g["7"]["inputs"]["positive"], ["r1r", 0])           # init_images[1] + 1 moodboard, chained
        self.assertEqual(g["r1r"]["inputs"]["conditioning"], ["r0r", 0])
        self.assertEqual(len(f.uploads), 3)
        bad = json.dumps({"model": "k.safetensors", "init_images": ["bm90IGEgcGljdHVyZQ=="]}).encode()
        self.assertEqual(eng.run("img2img", bad, 5)[0], 400)
        bad = json.dumps({"model": "k.safetensors", "denoising_strength": 1.5}).encode()
        self.assertEqual(eng.run("img2img", bad, 5)[0], 400)

    # -- edits: reference canvas, strength, masks ---------------------------
    def test_klein3_edit_at_denoise_1_keeps_the_canvas_as_a_reference(self):
        f, eng = self.fake(png_out=True)
        p = base64.b64encode(PNG).decode()
        self.assertEqual(eng.run("img2img", json.dumps({"model": "k.safetensors", "prompt": "x", "width": 64, "height": 64,
                                                        "init_images": [p], "denoising_strength": 1.0}).encode(), 30)[0], 200)
        g = f.prompts[-1]
        self.assertEqual(g["6"]["class_type"], "EmptyFlux2LatentImage")
        self.assertEqual(g["7"]["inputs"]["positive"], ["r0r", 0])          # the canvas is reference 0

    def test_strength_is_read_when_denoising_strength_is_absent(self):
        f, eng = self.fake(png_out=True)
        p = base64.b64encode(PNG).decode()
        self.assertEqual(eng.run("img2img", json.dumps({"model": "k.safetensors", "prompt": "x", "width": 64, "height": 64,
                                                        "init_images": [p], "strength": 0.4}).encode(), 30)[0], 200)
        self.assertEqual(f.prompts[-1]["7"]["inputs"]["denoise"], 0.4)
        self.assertEqual(eng.run("img2img", json.dumps({"model": "k.safetensors", "prompt": "x", "width": 64, "height": 64,
                                                        "init_images": [p], "strength": 0.4,
                                                        "denoising_strength": 0.7}).encode(), 30)[0], 200)
        self.assertEqual(f.prompts[-1]["7"]["inputs"]["denoise"], 0.7)     # the explicit name wins

    def test_mask_repaints_only_the_masked_area_in_every_recipe(self):
        f, eng = self.fake(png_out=True)
        p = base64.b64encode(PNG).decode()
        for m in ("k.safetensors", "flux-2-klein-4b.safetensors"):
            self.assertEqual(eng.run("img2img", json.dumps({"model": m, "prompt": "x", "width": 64, "height": 64,
                                                            "init_images": [p], "mask": p,
                                                            "denoising_strength": 1.0}).encode(), 30)[0], 200, m)
            g = f.prompts[-1]
            self.assertEqual(g["6"]["class_type"], "SetLatentNoiseMask", m)
            self.assertEqual(g["6"]["inputs"]["samples"], ["6e", 0])
            self.assertEqual(g["mm"]["inputs"]["channel"], "red")
            self.assertNotIn("mi", g)
            self.assertIn("r0r", g)                                         # canvas also the first reference
        self.assertEqual(eng.run("img2img", json.dumps({"model": "k.safetensors", "prompt": "x", "width": 64, "height": 64,
                                                        "init_images": [p], "mask": p, "inpainting_mask_invert": 1,
                                                        "denoising_strength": 0.8}).encode(), 30)[0], 200)
        g = f.prompts[-1]
        self.assertEqual(g["mm"]["inputs"]["image"], ["mi", 0])
        self.assertEqual(g["7"]["inputs"]["denoise"], 0.8)
        bad = json.dumps({"model": "k.safetensors", "prompt": "x", "mask": p}).encode()
        self.assertEqual(eng.run("img2img", bad, 5)[0], 400)               # a mask with no starting picture

    # -- picture and clip recipes ------------------------------------------
    def test_flux2_klein_has_its_own_recipe(self):
        f, eng = self.fake(png_out=True)
        p = base64.b64encode(PNG).decode()
        m = "flux-2-klein-4b.safetensors"
        self.assertEqual(eng.run("txt2img", json.dumps({"model": m, "prompt": "a", "width": 64, "height": 64,
                                                        "seed": 3}).encode(), 30)[0], 200)
        g = f.prompts[-1]
        self.assertEqual((g["2"]["inputs"]["clip_name"], g["2"]["inputs"]["type"]), (comfyui.FLUX2_CLIP, "flux2"))
        self.assertEqual(g["13"]["class_type"], "Flux2Scheduler")
        self.assertEqual(g["13"]["inputs"]["steps"], comfyui.FLUX2_STEPS)
        self.assertEqual(g["6"]["class_type"], "EmptyFlux2LatentImage")
        self.assertEqual(g["11"]["inputs"]["cfg"], 1.0)
        # img2img below 1: the starting picture is the latent, the schedule is stretched and split
        self.assertEqual(eng.run("img2img", json.dumps({"model": m, "prompt": "a", "width": 64, "height": 64, "seed": 3,
                                                        "steps": 4, "init_images": [p],
                                                        "denoising_strength": 0.5}).encode(), 30)[0], 200)
        g = f.prompts[-1]
        self.assertEqual(g["6"]["class_type"], "VAEEncode")
        self.assertEqual(g["13"]["inputs"]["steps"], 8)
        self.assertEqual(g["15"]["inputs"]["sigmas"], ["13s", 1])
        # an edit (denoise 1 with a canvas): the canvas becomes the first reference, the latent is empty
        self.assertEqual(eng.run("img2img", json.dumps({"model": m, "prompt": "blue", "width": 64, "height": 64,
                                                        "init_images": [p], "moodboard_images": [p],
                                                        "denoising_strength": 1.0}).encode(), 30)[0], 200)
        g = f.prompts[-1]
        self.assertEqual(g["6"]["class_type"], "EmptyFlux2LatentImage")
        self.assertEqual(g["11"]["inputs"]["positive"], ["r1r", 0])
        self.assertEqual(g["r0r"]["inputs"]["conditioning"], ["4", 0])

    def test_z_image_turbo_recipe_and_no_references(self):
        f, eng = self.fake(png_out=True)
        m = "z_image_turbo_bf16.safetensors"
        self.assertEqual(eng.run("txt2img", json.dumps({"model": m, "prompt": "a", "width": 64, "height": 64}).encode(),
                                 30)[0], 200)
        g = f.prompts[-1]
        self.assertEqual(g["2"]["inputs"]["type"], "lumina2")
        self.assertEqual(g["1s"]["class_type"], "ModelSamplingAuraFlow")
        self.assertEqual((g["7"]["inputs"]["sampler_name"], g["7"]["inputs"]["steps"]), ("res_multistep", comfyui.ZIMAGE_STEPS))
        p = base64.b64encode(PNG).decode()
        self.assertEqual(eng.run("img2img", json.dumps({"model": m, "init_images": [p], "moodboard_images": [p]}).encode(),
                                 5)[0], 400)

    def test_a_clip_on_txt2img_comes_back_the_draw_things_way(self):
        f, eng = self.fake()
        p = base64.b64encode(PNG).decode()
        st, _, raw = eng.run("img2img", json.dumps({"model": "Wan2_1-I2V-14B-480p_fp8_e4m3fn_scaled_KJ.safetensors",
                                                    "prompt": "waves", "width": W, "height": H, "num_frames": 6,
                                                    "init_images": [p], "steps": 4,
                                                    "guidance_scale": 5.0}).encode(), 30)
        self.assertEqual(st, 200, raw[:300])
        d = json.loads(raw)
        self.assertGreaterEqual(len(d["images"]), N - 1)
        self.assertEqual(base64.b64decode(d["images"][0])[:8], b"\x89PNG\r\n\x1a\n")
        g = f.prompts[-1]
        self.assertEqual(g["10"]["class_type"], "WanImageToVideo")
        self.assertEqual(g["10"]["inputs"]["length"], 9)                       # 4k+1
        self.assertEqual(g["10"]["inputs"]["clip_vision_output"], ["41", 0])
        self.assertEqual((g["7"]["inputs"]["steps"], g["7"]["inputs"]["cfg"]), (4, 5.0))
        # an I2V model with no start picture, and a T2V model with one, are refused (never silently changed)
        self.assertEqual(eng.run("txt2img", json.dumps({"model": "wan2.1_i2v_480p_14B_fp16.safetensors"}).encode(), 5)[0], 400)
        self.assertEqual(eng.run("img2img", json.dumps({"model": "wan2.1_t2v_1.3B_fp16.safetensors",
                                                        "init_images": [p]}).encode(), 5)[0], 400)
        # 5B TI2V without a start picture: text to video on the Wan 2.2 latent
        self.assertEqual(eng.run("txt2img", json.dumps({"model": "wan2.2_ti2v_5B_fp16.safetensors", "width": W,
                                                        "height": H, "num_frames": 5}).encode(), 30)[0], 200)
        g = f.prompts[-1]
        self.assertEqual(g["10"]["class_type"], "Wan22ImageToVideoLatent")
        self.assertEqual(g["3"]["inputs"]["vae_name"], "wan2.2_vae.safetensors")
        # the families
        fam = comfyui.video_family
        self.assertEqual([fam("wan2.1_fun_inp_v1.1_1.3B_bf16.safetensors"), fam("wan2.1_t2v_1.3B_fp16.safetensors"),
                          fam("minimax_h3_fl2va_pruned_bf16.safetensors"), fam("a.gguf"),
                          fam("flux-2-klein-4b.safetensors"), fam("wan2.2_s2v_14B_fp8_scaled.safetensors")],
                         ["wan21_fun_inp", "wan21_t2v", "h3_fl2va", "h3", None, None])

    def test_ltx_is_listed_from_checkpoints_and_drawn_in_two_stages(self):
        f, eng = self.fake(unets=["k.safetensors"], ckpts=["ltx-2.3-22b-dev-fp8.safetensors", "sd15.safetensors"])
        self.assertEqual(eng.list_models(), {"k.safetensors", "ltx-2.3-22b-dev-fp8.safetensors", "a.gguf", "b.gguf"})
        p = base64.b64encode(PNG).decode()
        st, _, raw = eng.run("img2img", json.dumps({"model": "ltx-2.3-22b-dev-fp8.safetensors", "prompt": "a", "width": 100,
                                                    "height": 70, "num_frames": 10, "init_images": [p]}).encode(), 30)
        self.assertEqual(st, 200, raw[:300])
        g = f.prompts[-1]
        self.assertEqual((g["10"]["inputs"]["width"], g["10"]["inputs"]["height"], g["10"]["inputs"]["length"]), (64, 64, 17))   # 128 floor, half size
        self.assertEqual(g["2"]["inputs"]["lora_name"], comfyui.LTX_DISTILLED_LORA)
        self.assertEqual((g["43"]["inputs"]["strength"], g["44"]["inputs"]["strength"]), (0.7, 1.0))
        self.assertEqual(g["12"]["inputs"]["video_latent"], ["43", 0])
        self.assertEqual(g["22"]["inputs"]["video_latent"], ["44", 0])
        st, _, raw = eng.run("video", body(model="ltx-2.3-22b-dev-fp8.safetensors", ref_audios=[]), 30)
        self.assertEqual(st, 200, raw[:300])
        self.assertIn("audio_data", json.loads(raw))                           # LTX makes sound

    def test_fl2va_uses_the_first_last_frame_node(self):
        f, eng = self.fake()
        p = base64.b64encode(PNG).decode()
        st, _, raw = eng.run("video", body(model="minimax_h3_fl2va_pruned_bf16.safetensors", ref_audios=[]), 30)
        self.assertEqual(st, 200, raw[:300])
        g = f.prompts[-1]
        self.assertEqual(g["10"]["class_type"], "MiniMaxH3ImageToVideo")
        self.assertEqual(g["10"]["inputs"]["first_frame"], ["30", 0])
        self.assertEqual(g["2"]["inputs"]["lora_name"], comfyui.FL2VA_LORA)
        self.assertEqual(eng.run("video", body(model="minimax_h3_fl2va_pruned_bf16.safetensors"), 5)[0], 400)  # + audio
        st, _, raw = eng.run("img2img", json.dumps({"model": "minimax_h3_fl2va_pruned_bf16.safetensors", "width": W,
                                                    "height": H, "num_frames": 6, "init_images": [p]}).encode(), 30)
        self.assertEqual(st, 200, raw[:300])
        self.assertIn("images", json.loads(raw))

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
