#!/usr/bin/env python3
"""several reference pictures/sounds, first/last frame and continue-a-clip, against fake servers only.
Nothing here contacts a real engine.

Run:  python3 -m unittest -v test_references_continue
"""
import base64
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engines import ENGINES, features_of, needs_of  # noqa: E402
from engines import a1111, comfyui  # noqa: E402
from test_engine_comfyui import FF, PNG, WAV, FakeComfy, body, make_mp4  # noqa: E402

B_PNG = base64.b64encode(PNG).decode()
B_WAV = base64.b64encode(WAV).decode()


def video_answer(w=8, h=6, n=30, audio=True):
    """A RenderPool video answer (the shape comfyui/mlx-serve return): frame k is filled with the value k."""
    raw = b"".join(bytes([k % 256]) * (w * h * 3) for k in range(n))
    d = {"frames": n, "width": w, "height": h, "fps": 24, "format": "rgb24", "data": base64.b64encode(raw).decode()}
    if audio:
        d.update({"audio_sample_rate": 44100, "audio_channels": 2, "audio_format": "pcm_s16le",
                  "audio_data": base64.b64encode(b"\x01\x00" * 2 * 44100 * 2).decode()})
    return d


class TestNeeds(unittest.TestCase):
    def test_what_a_job_needs(self):
        self.assertEqual(needs_of("video", {"ref_images": ["a"]}), frozenset())
        self.assertEqual(needs_of("video", {"ref_images": ["a", "b"]}), {"multi_ref"})
        self.assertEqual(needs_of("video", {"ref_audios": ["a", "b"]}), {"multi_ref"})
        self.assertEqual(needs_of("video", {"first_frame": "x"}), {"first_last"})
        self.assertEqual(needs_of("video", {"last_frame": "x"}), {"first_last"})
        self.assertEqual(needs_of("video", {"continue_from": {}}), {"continue"})
        self.assertEqual(needs_of("img2img", {"continue_from": {"images": ["a"]}}), {"continue"})
        # pictures: several init_images are a Draw Things moodboard, handled by the bridge, not a routed need
        self.assertEqual(needs_of("img2img", {"init_images": ["a", "b"]}), frozenset())
        self.assertEqual(needs_of("video", None), frozenset())

    def test_which_engine_honors_what(self):
        self.assertEqual(features_of(ENGINES["comfyui"], "video"), {"multi_ref", "first_last", "continue"})
        self.assertEqual(features_of(ENGINES["comfyui"], "img2img"), frozenset())   # its picture path continues nothing
        self.assertEqual(features_of(ENGINES["a1111"], "img2img"), {"continue"})
        self.assertEqual(features_of(ENGINES["a1111"], "txt2img"), {"continue"})
        self.assertEqual(features_of(ENGINES["mlxserve"], "video"), frozenset())   # nothing proven: never given these


class TestGraph(unittest.TestCase):
    def test_every_reference_is_wired_and_tagged(self):
        g = comfyui.build_graph("a.gguf", "three friends", 64, 64, 9, 1,
                                image_names=["i0.png", "i1.png", "i2.png"], audio_names=["a0.wav", "a1.wav"])
        ref = g["10"]["inputs"]
        self.assertEqual([ref["ref_images.ref_image_%d" % i] for i in range(3)], [["8", 0], ["81", 0], ["82", 0]])
        self.assertEqual([ref["ref_audios.ref_audio_%d" % i] for i in range(2)], [["9", 0], ["91", 0]])
        self.assertEqual(g["82"]["inputs"]["image"], "i2.png")
        self.assertTrue(ref["prompt"].startswith("<Picture 1> <Picture 2> <Picture 3> <Audio 1> <Audio 2> three"))

    def test_the_native_recipe_gets_them_too(self):
        g = comfyui.build_graph("big.safetensors", "x", 64, 64, 9, 1, image_names=["i0.png", "i1.png"],
                                first_name="f.png")
        self.assertEqual(g["10"]["inputs"]["ref_images.ref_image_1"], ["81", 0])
        self.assertEqual(g["11"]["inputs"]["conditioning"], ["31", 0])

    def test_first_and_last_frame_are_guides_in_a_chain(self):
        g = comfyui.build_graph("a.gguf", "x", 64, 64, 9, 1, first_name="f.png", last_name="l.png")
        self.assertEqual((g["31"]["inputs"]["frame_idx"], g["31"]["inputs"]["positive"]), (0, ["10", 0]))
        self.assertEqual((g["33"]["inputs"]["frame_idx"], g["33"]["inputs"]["positive"]), (-1, ["31", 0]))
        self.assertEqual(g["11"]["inputs"]["conditioning"], ["33", 0])
        self.assertEqual(g["30"]["inputs"]["image"], "f.png")

    def test_continue_pins_the_tail_and_trims_it_off(self):
        g = comfyui.build_graph("a.gguf", "x", 64, 64, 9, 1, ctx_name="t.mp4", ctx_len=39, ctx_audio=True)
        mc = g["36"]["inputs"]
        self.assertEqual((mc["context_length"], mc["context_frames"], mc["context_audio"]), ("39", ["35", 0], ["35", 1]))
        self.assertEqual(g["11"]["inputs"]["conditioning"], ["36", 0])
        self.assertEqual(g["37"]["inputs"]["trim_frames"], ["36", 1])
        self.assertEqual((g["18"]["inputs"]["images"], g["18"]["inputs"]["audio"]), (["37", 0], ["37", 1]))
        silent = comfyui.build_graph("a.gguf", "x", 64, 64, 9, 1, ctx_name="t.mp4")
        self.assertNotIn("context_audio", silent["36"]["inputs"])
        self.assertEqual(silent["36"]["inputs"]["context_length"], str(comfyui.DEFAULT_CONTEXT))

    def test_plain_clip_unchanged(self):
        g = comfyui.build_graph("a.gguf", "x", 64, 64, 9, 1, "i.png", "a.wav")
        self.assertEqual(g["11"]["inputs"]["conditioning"], ["10", 0])
        self.assertEqual(g["18"]["inputs"]["images"], ["16", 0])
        for k in ("30", "31", "34", "36", "37", "81"):
            self.assertNotIn(k, g)


@unittest.skipUnless(FF, "ffmpeg not installed")
class TestTail(unittest.TestCase):
    def test_tail_of_a_video_answer_is_its_last_frames_with_sound(self):
        mp4, has_audio = comfyui.tail_mp4(FF, video_answer(n=30), 22)
        self.assertTrue(has_audio)
        raw, w, h, n, pcm, _ = comfyui.decode_mp4(FF, mp4)
        self.assertEqual((w, h), (8, 6))
        self.assertEqual(n, 22)
        # frame values 8..29 went in; x264 is lossy, so compare the first and last frame's mean loosely
        px = w * h * 3
        first, last = sum(raw[:px]) / px, sum(raw[(n - 1) * px:n * px]) / px
        self.assertLess(abs(first - 8), 4, first)
        self.assertLess(abs(last - 29), 4, last)
        self.assertGreater(len(pcm), 0)

    def test_tail_of_a_draw_things_answer(self):
        mp4, has_audio = comfyui.tail_mp4(FF, {"images": [B_PNG] * 5}, 22)
        self.assertFalse(has_audio)
        self.assertEqual(comfyui.decode_mp4(FF, mp4)[3], 5)

    def test_bad_previous_answers(self):
        for bad in ("a string", {}, {"images": []}, {"data": "", "width": 8, "height": 6}):
            with self.assertRaises(ValueError):
                comfyui.tail_mp4(FF, bad, 22)


@unittest.skipUnless(FF, "ffmpeg not installed")
class TestEngineRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mp4 = make_mp4()

    def setUp(self):
        self.fakes = []

    def tearDown(self):
        for f in self.fakes:
            f.stop()

    def fake(self):
        f = FakeComfy(self.mp4)
        self.fakes.append(f)
        return f, ENGINES["comfyui"](f.url, {"name": "c"})

    def test_three_pictures_two_sounds_first_and_continue_reach_the_graph(self):
        f, eng = self.fake()
        st, _, raw = eng.run("video", body(ref_images=[B_PNG] * 3, ref_audios=[B_WAV] * 2, last_frame=B_PNG,
                                           continue_from=video_answer(), continue_frames=5), 30)
        self.assertEqual(st, 200, raw[:300])
        g = f.prompts[0]
        self.assertIn("ref_image_2", " ".join(g["10"]["inputs"]))
        self.assertEqual(g["36"]["inputs"]["context_length"], "5")
        self.assertEqual(g["33"]["inputs"]["frame_idx"], -1)
        self.assertEqual(sum(1 for u in f.uploads if u.endswith("continue.mp4")), 1)
        self.assertEqual(len(f.uploads), 3 + 2 + 1 + 1)

    def test_limits_and_conflicts_are_400_before_anything_is_queued(self):
        f, eng = self.fake()
        cases = [dict(ref_images=[B_PNG] * 10), dict(ref_audios=[B_WAV] * 4), dict(ref_videos=["x"]),
                 dict(first_frame=B_PNG, continue_from=video_answer()), dict(continue_from=video_answer(), continue_frames=7),
                 dict(continue_from="nope"), dict(first_frame=base64.b64encode(b"junk").decode())]
        for kw in cases:
            st, _, raw = eng.run("video", body(**kw), 30)
            self.assertEqual(st, 400, (kw.keys(), raw[:200]))
        self.assertEqual(f.prompts, [])


class TestDrawThingsContinue(unittest.TestCase):
    def test_last_draw_things_frame_becomes_the_start_picture(self):
        ep, b = a1111.continue_as_start(json.dumps({"model": "wan", "num_frames": 17, "prompt": "x",
                                                    "continue_from": {"images": ["first", "middle", "LAST"]}}))
        d = json.loads(b)
        self.assertEqual((ep, d["init_images"], d["denoising_strength"]), ("img2img", ["LAST"], 1.0))
        self.assertNotIn("continue_from", d)

    def test_last_frame_of_a_video_answer_is_encoded_as_png(self):
        ep, b = a1111.continue_as_start(json.dumps({"continue_from": video_answer(w=4, h=3, n=7, audio=False),
                                                    "denoising_strength": 0.9}))
        d = json.loads(b)
        png = base64.b64decode(d["init_images"][0])
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual((int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")), (4, 3))
        self.assertEqual(d["denoising_strength"], 0.9)     # a caller's own strength is kept
        import zlib
        idat = png[png.index(b"IDAT") + 4:]
        self.assertEqual(set(zlib.decompressobj().decompress(idat)[1:4 * 3 + 1]), {6})   # the LAST frame (value 6)

    def test_refusals(self):
        for bad in ({"continue_from": "x"}, {"continue_from": {}},
                    {"continue_from": {"images": ["a"]}, "init_images": ["b"]}):
            with self.assertRaises(ValueError):
                a1111.continue_as_start(json.dumps(bad))


class TestRouting(unittest.TestCase):
    """Broker.model_for / holders: a job with request features goes only to an engine that honors them all."""

    def setUp(self):
        import types
        import renderpool
        self.rp = renderpool

        def box(name, engine):
            return types.SimpleNamespace(name=name, engine=ENGINES[engine], rec={"abilities": ["video", "image"]})
        self.mlx, self.comfy, self.dt = box("mac_mlx", "mlxserve"), box("mini_comfy", "comfyui"), box("mac", "a1111")
        self.broker = types.SimpleNamespace(boxes=[self.mlx, self.comfy, self.dt], kind_of=lambda m: "video",
                                            file_on=lambda b, m: m, prompt_test_file=lambda b, m: None)

    def item(self, endpoint, needs=()):
        params = json.dumps({"needs": sorted(needs)} if needs else {"prompt": "x"})
        return {"pin": "", "endpoint": endpoint, "model": "h3", "params": params}

    def runs_on(self, item):
        return sorted(b.name for b in self.broker.boxes if self.rp.Broker.model_for(self.broker, item, b))

    def test_dispatch_skips_engines_that_would_drop_a_field(self):
        self.assertEqual(self.runs_on(self.item("video")), ["mac_mlx", "mini_comfy"])
        for need in ("multi_ref", "first_last", "continue"):
            self.assertEqual(self.runs_on(self.item("video", [need])), ["mini_comfy"], need)
        self.assertEqual(self.runs_on(self.item("img2img", ["continue"])), ["mac"])
        self.assertEqual(self.runs_on(self.item("img2img", ["first_last"])), [])

    def test_submit_check_sees_the_same_rule(self):
        h = lambda needs: sorted(b.name for b in self.rp.Broker.holders(self.broker, "h3", "", "video", frozenset(needs)))
        self.assertEqual(h(()), ["mac_mlx", "mini_comfy"])
        self.assertEqual(h(("multi_ref",)), ["mini_comfy"])
        self.assertEqual(h(("multi_ref", "nonsense")), [])

    def test_a_clip_model_on_a_picture_endpoint_reaches_comfyui_as_a_clip(self):
        # H3 sent to /sdapi/v1/txt2img once went to comfyui and was built as a FLUX picture graph, so comfyui was
        # kept off picture endpoints for clips. Now comfyui picks the recipe by file (video_family) and
        # answers a txt2img/img2img clip the Draw Things way (test_engine_comfyui: test_a_clip_on_txt2img_*).
        self.assertEqual(self.runs_on(self.item("txt2img")), ["mac", "mini_comfy"])
        h = lambda ep: sorted(b.name for b in self.rp.Broker.holders(self.broker, "h3", "", ep))
        self.assertEqual(h("txt2img"), ["mac", "mini_comfy"])
        self.assertEqual(h("video"), ["mac_mlx", "mini_comfy"])
        self.broker.kind_of = lambda m: "image"                               # and a picture model never on video
        self.assertEqual(h("video"), [])
        self.assertEqual(h("txt2img"), ["mac", "mini_comfy"])

    def test_old_rows_without_needs_still_run(self):
        self.assertEqual(self.rp.item_needs({"params": None}), frozenset())
        self.assertEqual(self.rp.item_needs({"params": "not json"}), frozenset())


if __name__ == "__main__":
    unittest.main()
