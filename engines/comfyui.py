"""ComfyUI engine: lip-synced video (MiniMax H3 Ref2VA, GGUF build) on a ComfyUI box.

Why: a machine with too little memory for the full-precision H3 model can run a pruned 4-bit GGUF through
ComfyUI. As a RenderPool box it takes the same /v1/video/generations job the mlx-serve engine takes and answers
in the SAME shape (base64 raw RGB frames + PCM audio), so callers and RenderPool's gallery cannot tell the two apart.

- is_up: GET /system_stats answers 200.
- list_models: the GGUF files ComfyUI's UnetLoaderGGUF can load, but only when the H3 Ref2VA node is installed
  (else an empty set: the box holds nothing it can run). A box model_map points the caller's model name
  (e.g. an "org/model" id) at one of these files.
- run("video", body): uploads ref_images[0] / ref_audios[0] to ComfyUI's input folder, queues the recipe graph
  below, waits on /history, fetches the mp4 with /view, decodes it with ffmpeg into raw rgb24 frames + s16le audio,
  then asks ComfyUI to unload its models (/free) so another engine on the same machine gets the memory back.

Recipe (the community "MacMax" MiniMax H3 Apple-silicon workflow, light setup): Q4_K_M GGUF +
H3-PK-Parasyte-Turbo LoRA 1.5, AdaLN strip, sigma shift 12/3, qwen3vl 4B fp8 text encoder + ClipProj v3.1 on the
CPU, er_sde / beta57, RECIPE_STEPS steps. Needs the ComfyUI-GGUF and ComfyUI-ClipProj node packs plus a pack that
provides the MiniMax H3 nodes, and the model files named below in ComfyUI's model folders.
The caller's `steps` is NOT used: callers size it for a turbo model (4); this recipe was validated at 8.
"""
import base64
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from engines import EngineDown, EngineTimeout

RECIPE_STEPS = 8
LORA = "H3-PK-Parasyte-Turbo.safetensors"
TEXT_ENCODER = "qwen3vl_4b_fp8_scaled.safetensors"
CLIP_PROJ = "mmh3-4b-ClipProj-v3.1.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
REF_NODE = "MiniMaxH3ReferenceToVideo"
FPS = 24
AUDIO_RATE = 44100
POLL_S = 2.0
FFMPEG_PATHS = ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg")


def _err(status, text):
    return status, "application/json", json.dumps({"error": text}).encode("utf-8")


def find_ffmpeg():
    for p in FFMPEG_PATHS:
        if os.access(p, os.X_OK):
            return p
    return shutil.which("ffmpeg")


def snap_frames(n):
    """-> the frame count sent to the H3 node: the caller's count, at least 9 (the node rounds it itself)."""
    return max(9, int(n))


def build_graph(unet, prompt, w, h, frames, seed, image_name=None, audio_name=None, prefix="renderpool/clip"):
    """-> the ComfyUI API graph for one Ref2VA clip."""
    tags = []
    if image_name and "<Picture" not in prompt:
        tags.append("<Picture 1>")
    if audio_name and "<Audio" not in prompt:
        tags.append("<Audio 1>")
    text = (" ".join(tags) + " " + prompt).strip() if tags else prompt
    ref = {"clip": ["5", 0], "vae": ["6", 0], "audio_vae": ["7", 0], "prompt": text,
           "width": int(w), "height": int(h), "length": snap_frames(frames), "ref_image_size": "match"}
    g = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": unet}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": LORA, "strength_model": 1.5}},
        "3": {"class_type": "H3AdaLNLoRAFix", "inputs": {"model": ["2", 0], "mode": "strip"}},
        "4": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["3", 0], "shift_video": 12, "shift_audio": 3}},
        "5": {"class_type": "ClipProjLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "auto",
                                                          "projection": CLIP_PROJ, "device": "cpu", "mode": "resident"}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}},
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
        "10": {"class_type": REF_NODE, "inputs": ref},
        "11": {"class_type": "BasicGuider", "inputs": {"model": ["4", 0], "conditioning": ["10", 0]}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "er_sde"}},
        "13": {"class_type": "BasicScheduler", "inputs": {"model": ["4", 0], "scheduler": "beta57",
                                                          "steps": RECIPE_STEPS, "denoise": 1}},
        "14": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed) % (2 ** 63)}},
        "15": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["14", 0], "guider": ["11", 0], "sampler": ["12", 0],
                                                                 "sigmas": ["13", 0], "latent_image": ["10", 1]}},
        "16": {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["6", 0]}},
        "17": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["15", 0], "vae": ["7", 0]}},
        "18": {"class_type": "CreateVideo", "inputs": {"images": ["16", 0], "audio": ["17", 0], "fps": FPS, "bit_depth": 8}},
        "19": {"class_type": "SaveVideo", "inputs": {"video": ["18", 0], "filename_prefix": prefix,
                                                     "format": "auto", "codec": "auto"}},
    }
    if image_name:
        g["8"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
        ref["ref_images.ref_image_0"] = ["8", 0]
    if audio_name:
        g["9"] = {"class_type": "LoadAudio", "inputs": {"audio": audio_name}}
        ref["ref_audios.ref_audio_0"] = ["9", 0]
    return g


def _sniff_ext(raw, kind):
    if kind == "image":
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            return ".png"
        if raw[:3] == b"\xff\xd8\xff":
            return ".jpg"
        if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            return ".webp"
        return None
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return ".wav"
    if raw[:3] == b"ID3" or raw[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return ".mp3"
    if raw[:4] == b"fLaC":
        return ".flac"
    return None


def decode_mp4(ffmpeg, mp4, timeout=300):
    """-> (raw rgb24 bytes, w, h, n, pcm s16le bytes or b"", channels) for an mp4, via ffmpeg/ffprobe-free probing."""
    import tempfile
    d = tempfile.mkdtemp(prefix="renderpool-comfy-")
    try:
        src = os.path.join(d, "in.mp4")
        with open(src, "wb") as f:
            f.write(mp4)
        # size from a one-frame png (no ffprobe needed)
        png = os.path.join(d, "f.png")
        subprocess.run([ffmpeg, "-v", "error", "-i", src, "-frames:v", "1", "-y", png], check=True, timeout=timeout,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        with open(png, "rb") as f:
            head = f.read(24)
        w, h = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
        raw = subprocess.run([ffmpeg, "-v", "error", "-i", src, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             check=True, timeout=timeout, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE).stdout
        a = subprocess.run([ffmpeg, "-v", "error", "-i", src, "-vn", "-f", "s16le", "-acodec", "pcm_s16le",
                            "-ar", str(AUDIO_RATE), "-ac", "2", "-"],
                           timeout=timeout, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        pcm = a.stdout if a.returncode == 0 else b""
        px = w * h * 3
        n = len(raw) // px if px else 0
        return raw, w, h, n, pcm, 2
    finally:
        shutil.rmtree(d, ignore_errors=True)


class ComfyUIEngine(object):
    ENDPOINTS = ("video",)

    def __init__(self, base_url, box, run_cmd=None, dt_models_dir=None):
        self.base_url = base_url.rstrip("/")
        self.box = box
        self.last_error = ""
        self.ffmpeg = find_ffmpeg()

    # -- HTTP helpers --------------------------------------------------------------------------
    def _get(self, path, timeout):
        with urllib.request.urlopen(self.base_url + path, timeout=timeout) as r:
            return r.read()

    def _post_json(self, path, obj, timeout):
        req = urllib.request.Request(self.base_url + path, data=json.dumps(obj).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    def _upload(self, raw, name, timeout):
        """POST /upload/image (ComfyUI's one upload route; it stores audio too) -> the stored name."""
        b = "----renderpool" + uuid.uuid4().hex
        body = (("--%s\r\nContent-Disposition: form-data; name=\"image\"; filename=\"%s\"\r\n"
                 "Content-Type: application/octet-stream\r\n\r\n" % (b, name)).encode() + raw +
                ("\r\n--%s\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--%s--\r\n" % (b, b)).encode())
        req = urllib.request.Request(self.base_url + "/upload/image", data=body,
                                     headers={"Content-Type": "multipart/form-data; boundary=" + b})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            got = json.loads(r.read().decode("utf-8"))
        sub = got.get("subfolder") or ""
        return (sub + "/" if sub else "") + got["name"]

    # -- the contract ----------------------------------------------------------------------------
    def is_up(self, timeout):
        try:
            with urllib.request.urlopen(self.base_url + "/system_stats", timeout=timeout) as r:
                return r.status == 200 and isinstance(json.loads(r.read().decode("utf-8")), dict)
        except Exception:  # noqa: BLE001 - any failure means "not answering"
            return False

    def list_models(self):
        try:
            info = json.loads(self._get("/object_info/" + REF_NODE, 10).decode("utf-8"))
            if REF_NODE not in info:
                self.last_error = "ComfyUI has no %s node" % REF_NODE
                return set()
            u = json.loads(self._get("/object_info/UnetLoaderGGUF", 10).decode("utf-8"))
            names = u["UnetLoaderGGUF"]["input"]["required"]["unet_name"][0]
            self.last_error = ""
            return set(n for n in names if isinstance(n, str))
        except Exception as e:  # noqa: BLE001 - unknown inventory
            self.last_error = ("%s: %s" % (type(e).__name__, e))[:200]
            return None

    def run(self, endpoint, body, timeout):
        if endpoint not in self.ENDPOINTS:
            return _err(404, "RenderPool: box %s runs video clips only" % self.box.get("name"))
        if not self.ffmpeg:
            return _err(500, "RenderPool: ffmpeg not found on the RenderPool machine (needed to unpack ComfyUI's mp4)")
        try:
            d = json.loads(body.decode("utf-8") if isinstance(body, bytes) else body)
            unet = d["model"]
            w, h = int(d.get("width") or 352), int(d.get("height") or 608)
            frames = int(d.get("num_frames") or 49)
            seed = int(d.get("seed") if d.get("seed") is not None else int(time.time()))
            prompt = str(d.get("prompt") or "")
            imgs = d.get("ref_images") or []
            auds = d.get("ref_audios") or []
        except (ValueError, KeyError, TypeError) as e:
            return _err(400, "RenderPool: bad clip request: %s" % e)
        deadline = time.time() + float(timeout)
        tag = uuid.uuid4().hex[:12]
        try:
            names = {}
            for kind, lst in (("image", imgs), ("audio", auds)):
                if not lst:
                    continue
                try:
                    raw = base64.b64decode(lst[0], validate=False)
                except (ValueError, TypeError):
                    return _err(400, "RenderPool: ref_%ss[0] is not base64" % kind)
                ext = _sniff_ext(raw, kind)
                if not ext:
                    return _err(400, "RenderPool: ref_%ss[0] is not a %s file this engine reads" % (kind, kind))
                names[kind] = self._upload(raw, "renderpool-%s-%s%s" % (tag, kind, ext), 60)
            g = build_graph(unet, prompt, w, h, frames, seed, names.get("image"), names.get("audio"),
                            prefix="renderpool/" + tag)
            try:
                pid = json.loads(self._post_json("/prompt", {"prompt": g, "client_id": tag}, 60).decode("utf-8"))["prompt_id"]
            except urllib.error.HTTPError as e:
                return e.code, "application/json", e.read()
            hist = None
            while True:
                if time.time() > deadline:
                    try:
                        self._post_json("/interrupt", {}, 10)
                    except Exception:  # noqa: BLE001
                        pass
                    raise EngineTimeout("timed out after %ss" % timeout)
                time.sleep(POLL_S)
                hist = json.loads(self._get("/history/" + pid, 30).decode("utf-8")).get(pid)
                st = (hist or {}).get("status") or {}
                if st.get("completed") or st.get("status_str") == "error":
                    break
            st = hist.get("status") or {}
            if not st.get("completed"):
                msgs = [m[1] for m in st.get("messages", []) if m and m[0] == "execution_error"]
                why = (msgs[0].get("node_type", "") + ": " + str(msgs[0].get("exception_message", ""))) if msgs else "error"
                return _err(500, "RenderPool: ComfyUI failed the clip: %s" % why[:400])
            vids = [f for n in (hist.get("outputs") or {}).values() for k in ("videos", "images", "gifs")
                    for f in n.get(k, []) if str(f.get("filename", "")).endswith(".mp4")]
            if not vids:
                return _err(500, "RenderPool: ComfyUI finished but saved no mp4")
            v = vids[0]
            q = urllib.parse.urlencode({"filename": v["filename"], "subfolder": v.get("subfolder", ""),
                                        "type": v.get("type", "output")})
            mp4 = self._get("/view?" + q, 120)
            try:
                raw, vw, vh, n, pcm, ch = decode_mp4(self.ffmpeg, mp4)
            except (subprocess.SubprocessError, ValueError) as e:
                return _err(500, "RenderPool: could not unpack ComfyUI's mp4: %s" % str(e)[:200])
            if not n:
                return _err(500, "RenderPool: the mp4 ComfyUI saved has no frames")
            out = {"created": int(time.time()), "frames": n, "width": vw, "height": vh, "fps": FPS, "format": "rgb24",
                   "data": base64.b64encode(raw[:n * vw * vh * 3]).decode("ascii")}
            if pcm:
                out.update({"audio_sample_rate": AUDIO_RATE, "audio_channels": ch, "audio_format": "pcm_s16le",
                            "audio_data": base64.b64encode(pcm).decode("ascii")})
            return 200, "application/json", json.dumps(out).encode("utf-8")
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError):
                return e.code, "application/json", e.read()
            raise EngineDown("ComfyUI not answering: %s" % e)
        finally:
            try:   # give the memory back to other engines on the same machine
                self._post_json("/free", {"unload_models": True, "free_memory": True}, 15)
            except Exception:  # noqa: BLE001
                pass
