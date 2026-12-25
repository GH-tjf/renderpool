"""ComfyUI engine: lip-synced video (MiniMax H3 Ref2VA, GGUF build) on a ComfyUI box.

Why: a machine with too little memory for the full-precision H3 model can run a pruned 4-bit GGUF through
ComfyUI. As a RenderPool box it takes the same /v1/video/generations job the mlx-serve engine takes and answers
in the SAME shape (base64 raw RGB frames + PCM audio), so callers and RenderPool's gallery cannot tell the two apart.

- is_up: GET /system_stats answers 200.
- list_models: the GGUF files ComfyUI's UnetLoaderGGUF can load, but only when the H3 Ref2VA node is installed
  (else an empty set: the box holds nothing it can run). A box model_map points the caller's model name
  (e.g. an "org/model" id) at one of these files.
- run("video", body): uploads every ref_images (<=9) / ref_audios (<=3), first_frame / last_frame and a continue_from
  tail (see wire_extras) to ComfyUI's input folder, queues the recipe graph
  below, waits on /history, fetches the mp4 with /view, decodes it with ffmpeg into raw rgb24 frames + s16le audio,
  then asks ComfyUI to unload its models (/free) so another engine on the same machine gets the memory back.

Recipe (the community "MacMax" MiniMax H3 Apple-silicon workflow, light setup): Q4_K_M GGUF +
H3-PK-Parasyte-Turbo LoRA 1.5, AdaLN strip, sigma shift 12/3, qwen3vl 4B fp8 text encoder + ClipProj v3.1 on the
CPU, er_sde / beta57, RECIPE_STEPS steps. Needs the ComfyUI-GGUF and ComfyUI-ClipProj node packs plus a pack that
provides the MiniMax H3 nodes, and the model files named below in ComfyUI's model folders.
The caller's `steps` is NOT used: callers size it for a turbo model (4); this recipe was validated at 8.

Full-size boxes: a model file that is NOT a .gguf runs ComfyUI's own recipe instead (the
video_minimax_h3_r2v template): UNETLoader + the LightX2V ref2v turbo LoRA, the 32B NVFP4 text encoder, res_multistep /
simple, NATIVE_H3_STEPS steps. Those boxes keep their models loaded (no /free): nothing else shares their memory.
They also draw pictures: txt2img / img2img with FLUX 3 Klein (the image_flux3_klein_distilled templates), answered in
A1111's shape ({"images": [base64 png]}) so RenderPool treats them like a Draw Things box. init_images[0] is the
starting picture (denoising_strength); init_images[1:] then moodboard_images become ReferenceLatent references.
"""
import base64
import http.client
import json
import os
import re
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
# full-size (non-GGUF) H3, ComfyUI's own template recipe
NATIVE_H3_STEPS = 4
NATIVE_H3_LORA = "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
NATIVE_H3_CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
# FLUX 3 Klein pictures
KLEIN_CLIP = "qwen3vl_4b_bf16.safetensors"
KLEIN_VAE = "flux2-vae.safetensors"
IMAGE_STEPS = 8          # when the caller names none (Draw Things' klein default here)
# FLUX.2 klein 4B: Comfy-Org/flux2-klein files
FLUX2_CLIP = "qwen_3_4b.safetensors"
FLUX2_VAE = "flux2-vae.safetensors"
FLUX2_STEPS = 4          # the distilled klein's own step count (ComfyUI template)
# Z-Image Turbo (Comfy-Org/z_image_turbo, image_z_image_turbo template)
ZIMAGE_CLIP = "qwen_3_4b.safetensors"
ZIMAGE_VAE = "ae.safetensors"
ZIMAGE_STEPS = 8
# MiniMax H3 FL2VA (first/last frame), LightX2V turbo LoRA
FL2VA_LORA = "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors"
# Wan clips (ComfyUI templates image_to_video_wan, text_to_video_wan, wan2.1_fun_inp, video_wan2_2_5B_ti2v)
WAN_CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
WAN_CLIP_VISION = "clip_vision_h.safetensors"
WAN_NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
                "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
                "杂乱的背景，三条腿，背景人很多，倒着走")
# LTX-2.3 22B distilled (video_ltx2_3_t2v / _i2v templates)
LTX_DISTILLED_LORA = "ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors"
LTX_TEXT_ENCODER = "gemma_3_12B_it_fp4_mixed.safetensors"
LTX_UPSCALER = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
LTX_NEGATIVE = "pc game, console game, video game, cartoon, childish, ugly"
LTX_FPS = 24
WAN_DEFAULTS = {   # the templates' own values; a caller's steps / guidance_scale / shift / fps win
    "wan21_i2v": {"steps": 20, "cfg": 6.0, "shift": 8.0, "fps": 16, "vae": "wan_2.1_vae.safetensors"},
    "wan21_t2v": {"steps": 30, "cfg": 6.0, "shift": 8.0, "fps": 16, "vae": "wan_2.1_vae.safetensors"},
    "wan21_fun_inp": {"steps": 20, "cfg": 6.0, "shift": 5.0, "fps": 16, "vae": "wan_2.1_vae.safetensors"},
    "wan22_5b": {"steps": 20, "cfg": 5.0, "shift": 8.0, "fps": 24, "vae": "wan2.2_vae.safetensors"},
}
IMAGE_SAMPLER = "euler"
FPS = 24
AUDIO_RATE = 44100
POLL_S = 2.0
POLL_TRIES = 3       # so many polls in a row must fail, or miss the job, before it counts
FFMPEG_PATHS = ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg")
# limits of MiniMaxH3ReferenceToVideo (ref_images autogrow max 9, ref_audios max 3) and the tail lengths
# MiniMaxH3MotionContext offers (whole latent steps; 22 = "nearly seamless"), read from the node
MAX_REF_IMAGES = 9
MAX_REF_AUDIOS = 3
CONTEXT_LENGTHS = (5, 22, 39, 56)
DEFAULT_CONTEXT = 22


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


def native_frames(n):
    """-> a length the core H3 node takes: 5 + 17k, at least the caller's count (same rule as its template)."""
    n = max(5, int(n))
    return n + (5 - n % 17) % 17


def snap32(v):
    """-> v rounded to a multiple of 32, at least 64 (the H3 and Flux latent nodes step by 32 / 16)."""
    return max(64, int(round(int(v) / 32.0)) * 32)


def _names(one, many):
    """-> the list of uploaded names: `many` when given, else [one] / []."""
    if many:
        return list(many)
    return [one] if one else []


def tagged_prompt(prompt, n_images, n_audios):
    """-> the prompt with <Picture k> / <Audio k> tags for every reference, unless the caller wrote its own."""
    tags = []
    if n_images and "<Picture" not in prompt:
        tags += ["<Picture %d>" % (i + 1) for i in range(n_images)]
    if n_audios and "<Audio" not in prompt:
        tags += ["<Audio %d>" % (i + 1) for i in range(n_audios)]
    return (" ".join(tags) + " " + prompt).strip() if tags else prompt


def wire_extras(g, ref, image_names, audio_names, first_name=None, last_name=None, ctx_name=None,
                ctx_len=None, ctx_audio=False):
    """Wire every reference picture/sound into the Ref2VA node, then optional guides:
    first_frame / last_frame = MiniMaxH3AddGuide at frame 0 / -1; continue_from = MiniMaxH3MotionContext pinning the
    previous clip's tail (picture + sound) as never-denoised rows, and MiniMaxH3MotionContextTrim cutting those
    pinned frames off the decoded clip, so the answer holds only NEW frames that pick up where the old clip ended."""
    for i, name in enumerate(image_names):
        nid = "8" if i == 0 else "8%d" % i
        g[nid] = {"class_type": "LoadImage", "inputs": {"image": name}}
        ref["ref_images.ref_image_%d" % i] = [nid, 0]
    for i, name in enumerate(audio_names):
        nid = "9" if i == 0 else "9%d" % i
        g[nid] = {"class_type": "LoadAudio", "inputs": {"audio": name}}
        ref["ref_audios.ref_audio_%d" % i] = [nid, 0]
    cond = ["10", 0]
    for img_id, guide_id, name, idx in (("30", "31", first_name, 0), ("32", "33", last_name, -1)):
        if name:
            g[img_id] = {"class_type": "LoadImage", "inputs": {"image": name}}
            g[guide_id] = {"class_type": "MiniMaxH3AddGuide", "inputs": {"positive": cond, "latent": ["10", 1],
                                                                       "frame_idx": idx, "vae": ["6", 0],
                                                                       "image": [img_id, 0]}}
            cond = [guide_id, 0]
    if ctx_name:
        g["34"] = {"class_type": "LoadVideo", "inputs": {"file": ctx_name}}
        g["35"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["34", 0]}}
        mc = {"conditioning": cond, "vae": ["6", 0], "latent": ["10", 1],
              "context_length": str(int(ctx_len or DEFAULT_CONTEXT)),
              "audio_context_length": 18, "context_frames": ["35", 0]}
        if ctx_audio:
            mc.update({"audio_vae": ["7", 0], "context_audio": ["35", 1]})
        g["36"] = {"class_type": "MiniMaxH3MotionContext", "inputs": mc}
        cond = ["36", 0]
        g["37"] = {"class_type": "MiniMaxH3MotionContextTrim", "inputs": {"images": ["16", 0], "trim_frames": ["36", 1],
                                                                          "audio": ["17", 0], "fps": float(FPS)}}
        g["18"]["inputs"]["images"] = ["37", 0]
        g["18"]["inputs"]["audio"] = ["37", 1]
    g["11"]["inputs"]["conditioning"] = cond
    return g


def build_native_graph(unet, prompt, w, h, frames, seed, image_name=None, audio_name=None, prefix="renderpool/clip",
                       image_names=None, audio_names=None, **extras):
    """-> ComfyUI's own Ref2VA recipe for a full-size model file (video_minimax_h3_r2v template + turbo LoRA)."""
    image_names, audio_names = _names(image_name, image_names), _names(audio_name, audio_names)
    text = tagged_prompt(prompt, len(image_names), len(audio_names))
    ref = {"clip": ["5", 0], "vae": ["6", 0], "audio_vae": ["7", 0], "prompt": text,
           "width": snap32(w), "height": snap32(h), "length": native_frames(frames), "ref_image_size": "match"}
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": NATIVE_H3_LORA,
                                                              "strength_model": 1.0}},
        "5": {"class_type": "CLIPLoader", "inputs": {"clip_name": NATIVE_H3_CLIP, "type": "minimax", "device": "default"}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}},
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
        "10": {"class_type": REF_NODE, "inputs": ref},
        "11": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["10", 0]}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "13": {"class_type": "BasicScheduler", "inputs": {"model": ["2", 0], "scheduler": "simple",
                                                          "steps": NATIVE_H3_STEPS, "denoise": 1}},
        "14": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed) % (2 ** 63)}},
        "15": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["14", 0], "guider": ["11", 0], "sampler": ["12", 0],
                                                                 "sigmas": ["13", 0], "latent_image": ["10", 1]}},
        "16": {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["6", 0]}},
        "17": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["15", 0], "vae": ["7", 0]}},
        "18": {"class_type": "CreateVideo", "inputs": {"images": ["16", 0], "audio": ["17", 0], "fps": FPS, "bit_depth": 8}},
        "19": {"class_type": "SaveVideo", "inputs": {"video": ["18", 0], "filename_prefix": prefix,
                                                     "format": "auto", "codec": "auto"}},
    }
    return wire_extras(g, ref, image_names, audio_names, **extras)


def image_family(unet):
    """-> which picture recipe a model file runs: "flux2" (FLUX.2 klein), "zimage" (Z-Image Turbo) or "flux3" (default)."""
    n = str(unet).lower()
    if "flux-2-klein" in n or "flux2-klein" in n or "flux2_klein" in n:
        return "flux2"
    if n.startswith("z_image") or n.startswith("z-image"):
        return "zimage"
    return "flux3"


def _ref_chain(g, pos, ref_names, vae):
    """Chain every reference picture into `pos` as a ReferenceLatent (1 MP, VAE-encoded) -> the new positive."""
    for i, name in enumerate(ref_names):
        li, sc, enc, rl = "r%dl" % i, "r%ds" % i, "r%de" % i, "r%dr" % i
        g[li] = {"class_type": "LoadImage", "inputs": {"image": name}}
        g[sc] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": [li, 0], "upscale_method": "lanczos",
                                                                     "megapixels": 1.0, "resolution_steps": 1}}
        g[enc] = {"class_type": "VAEEncode", "inputs": {"pixels": [sc, 0], "vae": vae}}
        g[rl] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": pos, "latent": [enc, 0]}}
        pos = [rl, 0]
    return pos


def _init_latent(g, init_name, w, h, vae, mask_name=None, invert=False):
    """VAE-encode the starting picture into g["6"] (scaled to w x h); with a mask (white = repaint, unless invert) the
    latent carries it as a noise mask, so the sampler repaints only that area and keeps the rest."""
    g["il"] = {"class_type": "LoadImage", "inputs": {"image": init_name}}
    g["is"] = {"class_type": "ImageScale", "inputs": {"image": ["il", 0], "upscale_method": "lanczos",
                                                      "width": w, "height": h, "crop": "center"}}
    g["6e"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["is", 0], "vae": vae}}
    if not mask_name:
        g["6"] = g.pop("6e")
        return
    g["ml"] = {"class_type": "LoadImage", "inputs": {"image": mask_name}}
    g["msc"] = {"class_type": "ImageScale", "inputs": {"image": ["ml", 0], "upscale_method": "nearest-exact",
                                                       "width": w, "height": h, "crop": "center"}}
    src = ["msc", 0]
    if invert:
        g["mi"] = {"class_type": "ImageInvert", "inputs": {"image": src}}
        src = ["mi", 0]
    g["mm"] = {"class_type": "ImageToMask", "inputs": {"image": src, "channel": "red"}}
    g["6"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["6e", 0], "mask": ["mm", 0]}}


def build_flux2_graph(unet, prompt, w, h, steps, seed, init_name=None, denoise=1.0, ref_names=(),
                      prefix="renderpool/img", mask_name=None, mask_invert=False):
    """-> a FLUX.2 klein picture graph (ComfyUI's image_flux2_klein_image_edit_4b_distilled template: CFGGuider 1,
    euler, Flux2Scheduler, ReferenceLatent refs). A starting picture below denoise 1 is img2img: the schedule is
    stretched to steps/denoise and SplitSigmasDenoise keeps its low end, so the caller's step count still runs.
    A starting picture AT denoise 1 is an edit (Draw Things' edit-model canvas): it becomes the first reference."""
    w, h = snap32(w), snap32(h)
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": FLUX2_CLIP, "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": FLUX2_VAE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "14": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed) % (2 ** 63)}},
    }
    refs = list(ref_names)
    img2img = bool(init_name) and float(denoise) < 1.0
    if init_name and not img2img:
        refs = [init_name] + refs
    pos = _ref_chain(g, ["4", 0], refs, ["3", 0])
    g["11"] = {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": pos, "negative": ["5", 0], "cfg": 1.0}}
    if img2img:
        total = max(int(steps), int(round(int(steps) / float(denoise))))
        g["13"] = {"class_type": "Flux2Scheduler", "inputs": {"steps": total, "width": w, "height": h}}
        g["13s"] = {"class_type": "SplitSigmasDenoise", "inputs": {"sigmas": ["13", 0], "denoise": float(denoise)}}
        sigmas = ["13s", 1]
        _init_latent(g, init_name, w, h, ["3", 0], mask_name, mask_invert)
    else:
        g["13"] = {"class_type": "Flux2Scheduler", "inputs": {"steps": int(steps), "width": w, "height": h}}
        sigmas = ["13", 0]
        if init_name and mask_name:   # inpaint at denoise 1: canvas is a reference AND the masked latent
            _init_latent(g, init_name, w, h, ["3", 0], mask_name, mask_invert)
        else:
            g["6"] = {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
    g["15"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["14", 0], "guider": ["11", 0],
                                                                 "sampler": ["12", 0], "sigmas": sigmas,
                                                                 "latent_image": ["6", 0]}}
    return g


def build_zimage_graph(unet, prompt, w, h, steps, seed, init_name=None, denoise=1.0, prefix="renderpool/img",
                       mask_name=None, mask_invert=False):
    """-> a Z-Image Turbo picture graph (ComfyUI's image_z_image_turbo template: lumina2 Qwen3-4B encoder, AuraFlow
    shift 3, KSampler res_multistep / simple, cfg 1). A starting picture is img2img at the caller's denoise."""
    w, h = snap32(w), snap32(h)
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "1s": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": ZIMAGE_CLIP, "type": "lumina2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": ZIMAGE_VAE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}},
    }
    if init_name:
        _init_latent(g, init_name, w, h, ["3", 0], mask_name, mask_invert)
    else:
        g["6"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
        denoise = 1.0
    g["7"] = {"class_type": "KSampler", "inputs": {"model": ["1s", 0], "seed": int(seed) % (2 ** 63), "steps": int(steps),
                                                   "cfg": 1.0, "sampler_name": "res_multistep", "scheduler": "simple",
                                                   "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
                                                   "denoise": float(denoise)}}
    return g


def default_image_steps(unet):
    return {"flux2": FLUX2_STEPS, "zimage": ZIMAGE_STEPS}.get(image_family(unet), IMAGE_STEPS)


def build_image_graph(unet, prompt, w, h, steps, seed, init_name=None, denoise=1.0, ref_names=(),
                      prefix="renderpool/img", mask_name=None, mask_invert=False):
    """-> a FLUX 3 Klein picture graph (image_flux3_klein_distilled_* templates): text only, or a starting picture
    (img2img, KSampler denoise) and/or reference pictures (ReferenceLatent, chained).
    Other picture families (image_family) get their own recipe: FLUX.2 klein, Z-Image Turbo."""
    fam = image_family(unet)
    if fam == "flux2":
        return build_flux2_graph(unet, prompt, w, h, steps, seed, init_name, denoise, ref_names, prefix,
                                 mask_name, mask_invert)
    if fam == "zimage":
        return build_zimage_graph(unet, prompt, w, h, steps, seed, init_name, denoise, prefix, mask_name, mask_invert)
    w, h = snap32(w), snap32(h)
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": KLEIN_CLIP, "type": "flux3", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": KLEIN_VAE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}},
    }
    pos = ["4", 0]
    # A starting picture AT denoise 1 is an edit,
    # as on Draw Things and in build_flux2_graph - it becomes the first reference instead of being noised away.
    ref_names = list(ref_names)
    if init_name and float(denoise) >= 1.0:
        ref_names = [init_name] + ref_names
    for i, name in enumerate(ref_names):
        li, sc, enc, rl = "r%dl" % i, "r%ds" % i, "r%de" % i, "r%dr" % i
        g[li] = {"class_type": "LoadImage", "inputs": {"image": name}}
        g[sc] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": [li, 0], "upscale_method": "lanczos",
                                                                     "megapixels": 1.0, "resolution_steps": 1}}
        g[enc] = {"class_type": "VAEEncode", "inputs": {"pixels": [sc, 0], "vae": ["3", 0]}}
        g[rl] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": pos, "latent": [enc, 0]}}
        pos = [rl, 0]
    g["5"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}}
    if init_name and (float(denoise) < 1.0 or mask_name):
        _init_latent(g, init_name, w, h, ["3", 0], mask_name, mask_invert)
    else:
        g["6"] = {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
        denoise = 1.0
    g["7"] = {"class_type": "KSampler", "inputs": {"model": ["1", 0], "seed": int(seed) % (2 ** 63), "steps": int(steps),
                                                   "cfg": 1.0, "sampler_name": IMAGE_SAMPLER, "scheduler": "simple",
                                                   "positive": pos, "negative": ["5", 0], "latent_image": ["6", 0],
                                                   "denoise": float(denoise)}}
    return g


def build_graph(unet, prompt, w, h, frames, seed, image_name=None, audio_name=None, prefix="renderpool/clip",
                image_names=None, audio_names=None, **extras):
    """-> the ComfyUI API graph for one Ref2VA clip.
    A full-size (non-.gguf) model file gets ComfyUI's own recipe instead (build_native_graph).
    extras: first_name, last_name, ctx_name, ctx_len, ctx_audio - see wire_extras."""
    if video_family(unet) == "h3_fl2va":   # first/last frame model: the first picture is the start frame
        names = _names(image_name, image_names)
        return build_fl2va_graph(unet, prompt, w, h, frames, seed, extras.get("first_name") or (names[0] if names else None),
                                 extras.get("last_name"), prefix)
    if not str(unet).lower().endswith(".gguf"):
        return build_native_graph(unet, prompt, w, h, frames, seed, image_name, audio_name, prefix,
                                  image_names, audio_names, **extras)
    image_names, audio_names = _names(image_name, image_names), _names(audio_name, audio_names)
    text = tagged_prompt(prompt, len(image_names), len(audio_names))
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
    return wire_extras(g, ref, image_names, audio_names, **extras)


def video_family(unet):
    """-> the clip recipe a model file runs, or None for a
    picture model: "h3" (MiniMax H3 Ref2VA, any .gguf too), "h3_fl2va", "wan21_i2v", "wan21_t2v", "wan21_fun_inp",
    "wan22_5b", "ltx"."""
    n = str(unet).lower()
    if "minimax_h3" in n or "h3-ref2va" in n or n.endswith(".gguf"):
        return "h3_fl2va" if "fl2va" in n else "h3"
    if "wan" in n:
        if "fun_inp" in n:
            return "wan21_fun_inp"
        if "ti2v" in n and "5b" in n:
            return "wan22_5b"
        if "i2v" in n and ("2.1" in n or "2_1" in n):
            return "wan21_i2v"
        if "t2v" in n and "1.3b" in n:
            return "wan21_t2v"
        return None
    if n.startswith("ltx"):
        return "ltx"
    return None


def wan_frames(n):
    """-> a Wan length (4k+1), at least the caller's count and at least 5."""
    n = max(5, int(n))
    return n + (1 - n % 4) % 4


def snap16(v):
    return max(64, int(round(int(v) / 16.0)) * 16)


def build_fl2va_graph(unet, prompt, w, h, frames, seed, first_name=None, last_name=None, prefix="renderpool/clip"):
    """-> MiniMax H3 FL2VA (first/last frame to video + sound): ComfyUI's video_minimax_h3_i2v template recipe
    (MiniMaxH3ImageToVideo, 32B NVFP4 encoder) with the LightX2V fl2v 4-step turbo LoRA, res_multistep / simple."""
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": FL2VA_LORA,
                                                              "strength_model": 1.0}},
        "5": {"class_type": "CLIPLoader", "inputs": {"clip_name": NATIVE_H3_CLIP, "type": "minimax", "device": "default"}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}},
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["5", 0], "vae": ["6", 0], "prompt": prompt,
                                                                 "width": snap32(w), "height": snap32(h),
                                                                 "length": native_frames(frames)}},
        "11": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["10", 0]}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "13": {"class_type": "BasicScheduler", "inputs": {"model": ["2", 0], "scheduler": "simple",
                                                          "steps": NATIVE_H3_STEPS, "denoise": 1}},
        "14": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed) % (2 ** 63)}},
        "15": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["14", 0], "guider": ["11", 0], "sampler": ["12", 0],
                                                                 "sigmas": ["13", 0], "latent_image": ["10", 1]}},
        "16": {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["6", 0]}},
        "17": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["15", 0], "vae": ["7", 0]}},
        "18": {"class_type": "CreateVideo", "inputs": {"images": ["16", 0], "audio": ["17", 0], "fps": FPS, "bit_depth": 8}},
        "19": {"class_type": "SaveVideo", "inputs": {"video": ["18", 0], "filename_prefix": prefix,
                                                     "format": "auto", "codec": "auto"}},
    }
    for img_id, key, name in (("30", "first_frame", first_name), ("32", "last_frame", last_name)):
        if name:
            g[img_id] = {"class_type": "LoadImage", "inputs": {"image": name}}
            g["10"]["inputs"][key] = [img_id, 0]
    return g


def build_wan_graph(fam, unet, prompt, w, h, frames, seed, steps=None, cfg=None, shift=None, negative=None,
                    start_name=None, end_name=None, fps=None, prefix="renderpool/clip"):
    """-> a Wan clip graph, one per ComfyUI template: wan21_i2v = image_to_video_wan (WanImageToVideo + CLIP vision),
    wan21_t2v = text_to_video_wan (EmptyHunyuanLatentVideo), wan21_fun_inp = wan2.1_fun_inp (WanFunInpaintToVideo),
    wan22_5b = video_wan2_2_5B_ti2v (Wan22ImageToVideoLatent). UMT5 encoder, ModelSamplingSD3, KSampler uni_pc / simple.
    -> (graph, fps)."""
    d = WAN_DEFAULTS[fam]
    steps = int(steps or d["steps"])
    cfg = float(cfg if cfg is not None else d["cfg"])
    shift = float(shift if shift is not None else d["shift"])
    fps = int(fps or d["fps"])
    if fam == "wan22_5b":
        w, h = snap32(w), snap32(h)
    else:
        w, h = snap16(w), snap16(h)
    length = wan_frames(frames)
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "1s": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": shift}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": WAN_CLIP, "type": "wan", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": d["vae"]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": WAN_NEGATIVE if negative is None
                                                                             else negative}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "18": {"class_type": "CreateVideo", "inputs": {"images": ["8", 0], "fps": fps}},
        "19": {"class_type": "SaveVideo", "inputs": {"video": ["18", 0], "filename_prefix": prefix,
                                                     "format": "auto", "codec": "auto"}},
    }
    pos, neg = ["4", 0], ["5", 0]
    if start_name:
        g["30"] = {"class_type": "LoadImage", "inputs": {"image": start_name}}
    if end_name:
        g["32"] = {"class_type": "LoadImage", "inputs": {"image": end_name}}
    if fam in ("wan21_i2v", "wan21_fun_inp") and start_name:
        g["40"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": WAN_CLIP_VISION}}
        g["41"] = {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["40", 0], "image": ["30", 0], "crop": "none"}}
    if fam in ("wan21_i2v", "wan21_fun_inp"):
        node = "WanImageToVideo" if fam == "wan21_i2v" else "WanFunInpaintToVideo"
        inp = {"positive": pos, "negative": neg, "vae": ["3", 0], "width": w, "height": h, "length": length,
               "batch_size": 1}
        if start_name:
            inp.update(start_image=["30", 0], clip_vision_output=["41", 0])
        if end_name and fam == "wan21_fun_inp":
            inp["end_image"] = ["32", 0]
        g["10"] = {"class_type": node, "inputs": inp}
        pos, neg, latent = ["10", 0], ["10", 1], ["10", 2]
    elif fam == "wan22_5b":
        inp = {"vae": ["3", 0], "width": w, "height": h, "length": length, "batch_size": 1}
        if start_name:
            inp["start_image"] = ["30", 0]
        g["10"] = {"class_type": "Wan22ImageToVideoLatent", "inputs": inp}
        latent = ["10", 0]
    else:   # wan21_t2v
        g["10"] = {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"width": w, "height": h, "length": length,
                                                                       "batch_size": 1}}
        latent = ["10", 0]
    g["7"] = {"class_type": "KSampler", "inputs": {"model": ["1s", 0], "seed": int(seed) % (2 ** 63), "steps": steps,
                                                   "cfg": cfg, "sampler_name": "uni_pc", "scheduler": "simple",
                                                   "positive": pos, "negative": neg, "latent_image": latent,
                                                   "denoise": 1.0}}
    return g, fps


def ltx_frames(n):
    """-> an LTX length (8k+1), at least the caller's count and at least 9."""
    n = max(9, int(n))
    return n + (1 - n % 8) % 8


def build_ltx_graph(ckpt, prompt, w, h, frames, seed, start_name=None, negative=None, fps=None,
                    prefix="renderpool/clip"):
    """-> LTX-2.3 22B distilled, ComfyUI's video_ltx2_3_t2v / _i2v template recipe: the dev fp8 checkpoint + the
    distilled 1.1 LoRA at 0.5, Gemma 3 12B encoder; stage 1 at half size (8 manual sigmas), x2 latent upscale, stage 2
    (3 sigmas); picture + sound. A start picture is pinned in both stages (0.7 then 1.0). -> (graph, fps)."""
    fps = int(fps or LTX_FPS)
    w, h = max(128, int(round(int(w) / 64.0)) * 64), max(128, int(round(int(h) / 64.0)) * 64)
    length = ltx_frames(frames)
    sd = int(seed) % (2 ** 63)
    g = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": LTX_DISTILLED_LORA,
                                                              "strength_model": 0.5}},
        "3": {"class_type": "LTXAVTextEncoderLoader", "inputs": {"text_encoder": LTX_TEXT_ENCODER, "ckpt_name": ckpt,
                                                                 "device": "default"}},
        "4": {"class_type": "LTXVAudioVAELoader", "inputs": {"ckpt_name": ckpt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": prompt}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": LTX_NEGATIVE if negative is None
                                                         else negative}},
        "7": {"class_type": "LTXVConditioning", "inputs": {"positive": ["5", 0], "negative": ["6", 0],
                                                           "frame_rate": float(fps)}},
        "10": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": w // 2, "height": h // 2, "length": length,
                                                                "batch_size": 1}},
        "11": {"class_type": "LTXVEmptyLatentAudio", "inputs": {"frames_number": length, "frame_rate": fps,
                                                                "batch_size": 1, "audio_vae": ["4", 0]}},
        "14": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "15": {"class_type": "CFGGuider", "inputs": {"model": ["2", 0], "positive": ["7", 0], "negative": ["7", 1],
                                                     "cfg": 1.0}},
        "16": {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, "
                                                                  "0.725, 0.421875, 0.0"}},
        "17": {"class_type": "RandomNoise", "inputs": {"noise_seed": sd}},
        "19": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["18", 0]}},
        "20": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": LTX_UPSCALER}},
        "21": {"class_type": "LTXVLatentUpsampler", "inputs": {"samples": ["19", 0], "upscale_model": ["20", 0],
                                                               "vae": ["1", 2]}},
        "24": {"class_type": "LTXVCropGuides", "inputs": {"positive": ["7", 0], "negative": ["7", 1],
                                                          "latent": ["19", 0]}},
        "25": {"class_type": "CFGGuider", "inputs": {"model": ["2", 0], "positive": ["24", 0], "negative": ["24", 1],
                                                     "cfg": 1.0}},
        "26": {"class_type": "ManualSigmas", "inputs": {"sigmas": "0.85, 0.7250, 0.4219, 0.0"}},
        "27": {"class_type": "RandomNoise", "inputs": {"noise_seed": (sd + 1) % (2 ** 63)}},
        "29": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["28", 0]}},
        "30": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["29", 0], "vae": ["1", 2], "tile_size": 768,
                                                          "overlap": 64, "temporal_size": 4096, "temporal_overlap": 4}},
        "31": {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["29", 1], "audio_vae": ["4", 0]}},
        "32": {"class_type": "CreateVideo", "inputs": {"images": ["30", 0], "audio": ["31", 0], "fps": fps}},
        "33": {"class_type": "SaveVideo", "inputs": {"video": ["32", 0], "filename_prefix": prefix,
                                                     "format": "auto", "codec": "auto"}},
    }
    v1, v2 = ["10", 0], ["21", 0]
    if start_name:
        g["40"] = {"class_type": "LoadImage", "inputs": {"image": start_name}}
        g["41"] = {"class_type": "ImageScale", "inputs": {"image": ["40", 0], "upscale_method": "lanczos",
                                                          "width": w, "height": h, "crop": "center"}}
        g["42"] = {"class_type": "LTXVPreprocess", "inputs": {"image": ["41", 0], "img_compression": 18}}
        g["43"] = {"class_type": "LTXVImgToVideoInplace", "inputs": {"vae": ["1", 2], "image": ["42", 0], "latent": v1,
                                                                     "strength": 0.7, "bypass": False}}
        g["44"] = {"class_type": "LTXVImgToVideoInplace", "inputs": {"vae": ["1", 2], "image": ["42", 0], "latent": v2,
                                                                     "strength": 1.0, "bypass": False}}
        v1, v2 = ["43", 0], ["44", 0]
    g["12"] = {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": v1, "audio_latent": ["11", 0]}}
    g["18"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["17", 0], "guider": ["15", 0], "sampler": ["14", 0],
                                                                 "sigmas": ["16", 0], "latent_image": ["12", 0]}}
    g["22"] = {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": v2, "audio_latent": ["19", 1]}}
    g["28"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["27", 0], "guider": ["25", 0], "sampler": ["14", 0],
                                                                 "sigmas": ["26", 0], "latent_image": ["22", 0]}}
    return g, fps


def mp4_to_pngs(ffmpeg, mp4, timeout=300):
    """-> [base64 png, ...], one per frame of an mp4 (Draw Things' clip answer shape)."""
    import tempfile
    d = tempfile.mkdtemp(prefix="renderpool-comfy-png-")
    try:
        src = os.path.join(d, "in.mp4")
        with open(src, "wb") as f:
            f.write(mp4)
        subprocess.run([ffmpeg, "-v", "error", "-i", src, "-f", "image2", os.path.join(d, "f%05d.png")], check=True,
                       timeout=timeout, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        out = []
        for name in sorted(x for x in os.listdir(d) if x.endswith(".png")):
            with open(os.path.join(d, name), "rb") as f:
                out.append(base64.b64encode(f.read()).decode("ascii"))
        return out
    finally:   # only the files this call made, one by one, then the empty folder (no recursive delete)
        for name in os.listdir(d):
            try:
                os.remove(os.path.join(d, name))
            except OSError:
                pass
        try:
            os.rmdir(d)
        except OSError:
            pass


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


def tail_mp4(ffmpeg, prev, n_frames, timeout=120):
    """continue_from -> (mp4 bytes of the previous clip's last n_frames frames + the matching tail sound, has_audio).
    prev is the previous clip's RenderPool answer, either shape:
      a video answer  {"data": base64 rgb24, "width", "height", "frames"[, "fps", "audio_data" s16le, "audio_sample_rate",
                       "audio_channels"]}
      a Draw Things answer  {"images": [base64 png, ...]} (frames, no sound)
    Raises ValueError for anything else."""
    import tempfile
    if not isinstance(prev, dict):
        raise ValueError("continue_from must be the previous clip's answer (an object)")
    d = tempfile.mkdtemp(prefix="renderpool-tail-")
    try:
        out = os.path.join(d, "tail.mp4")
        fps = int(prev.get("fps") or FPS)
        if prev.get("data"):
            w, h = int(prev["width"]), int(prev["height"])
            raw = base64.b64decode(prev["data"])
            px = w * h * 3
            n = len(raw) // px if px else 0
            if n < 1:
                raise ValueError("continue_from has no frames")
            k = min(n, int(n_frames))
            with open(os.path.join(d, "v.raw"), "wb") as f:
                f.write(raw[(n - k) * px:n * px])
            argv = [ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h),
                    "-r", str(fps), "-i", os.path.join(d, "v.raw")]
            pcm = base64.b64decode(prev["audio_data"]) if prev.get("audio_data") else b""
            if pcm:
                rate = int(prev.get("audio_sample_rate") or AUDIO_RATE)
                ch = int(prev.get("audio_channels") or 2)
                step = 2 * ch
                take = int(round(k / float(fps) * rate)) * step
                with open(os.path.join(d, "a.pcm"), "wb") as f:
                    f.write(pcm[-take:] if take and take < len(pcm) else pcm)
                argv += ["-f", "s16le", "-ar", str(rate), "-ac", str(ch), "-i", os.path.join(d, "a.pcm"),
                         "-c:a", "aac", "-shortest"]
        elif isinstance(prev.get("images"), list) and prev["images"]:
            pngs = prev["images"][-int(n_frames):]
            for i, b in enumerate(pngs):
                with open(os.path.join(d, "f%05d.png" % i), "wb") as f:
                    f.write(base64.b64decode(b))
            argv, pcm = [ffmpeg, "-v", "error", "-framerate", str(fps), "-i", os.path.join(d, "f%05d.png")], b""
        else:
            raise ValueError("continue_from needs the previous answer's data (video) or images (Draw Things)")
        # x264 + yuv420p need even sizes: pad an odd edge by one pixel rather than refuse the clip
        argv += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p",
                 "-y", out]
        subprocess.run(argv, check=True, timeout=timeout, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE)
        with open(out, "rb") as f:
            return f.read(), bool(pcm)
    finally:
        shutil.rmtree(d, ignore_errors=True)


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
    # request features beyond one picture + one sound that this engine honors on video (see engines.needs_of)
    FEATURES = {"video": frozenset(("multi_ref", "first_last", "continue"))}
    ENDPOINTS = ("video", "txt2img", "img2img")   # a box's `abilities` still decides which kinds it is given
    KIND_ENDPOINTS = {"image": ("txt2img", "img2img"), "video": ("video", "txt2img", "img2img")}
    # a clip model on txt2img/img2img: run() picks the recipe by
    # file (video_family) and answers a txt2img/img2img clip the Draw Things way, one png per frame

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

    class _BadB64(ValueError):
        """_put_b64 found no base64 or no file of the wanted kind (run_image answers None on it)"""

    def _put_b64(self, b64, kind, label, name, bad, strip=False, wrap=True):
        """The one decode + _sniff_ext + _upload for an uploaded picture/sound.
        name: the stored name with %s for the extension; bad: the not-this-kind message; strip: take off a data:
        prefix; wrap=False: a decode error goes up as raised (run_wan_video, as before)."""
        try:
            raw = base64.b64decode(b64.split(",", 1)[1] if strip and str(b64).startswith("data:") else b64,
                                   validate=False)
        except (ValueError, TypeError):
            if not wrap:
                raise
            raise self._BadB64("%s is not base64" % label)
        ext = _sniff_ext(raw, kind)
        if not ext:
            raise self._BadB64(bad)
        return self._upload(raw, name % ext, 60)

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

    def _loader_names(self, node, key="unet_name"):
        try:
            info = json.loads(self._get("/object_info/" + node, 10).decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:       # this ComfyUI has no such node
                return []
            raise
        if node not in info:
            return []
        return [n for n in info[node]["input"]["required"][key][0] if isinstance(n, str)]

    def list_models(self):
        """-> GGUF files (UnetLoaderGGUF, when installed) + full-size files (UNETLoader). Without the H3 Ref2VA
        node only the full-size files count (pictures); a GGUF is only ever an H3 clip here."""
        try:
            try:
                info = json.loads(self._get("/object_info/" + REF_NODE, 10).decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code != 404:       # this ComfyUI does not have the H3 node: pictures only (as _loader_names)
                    raise
                info = {}
            has_ref = REF_NODE in info
            names = set(self._loader_names("UNETLoader"))
            # LTX ships as a whole checkpoint (checkpoints/), the only checkpoint family this engine draws
            names |= set(n for n in self._loader_names("CheckpointLoaderSimple", "ckpt_name")
                         if video_family(n) == "ltx")
            if has_ref:
                names |= set(self._loader_names("UnetLoaderGGUF"))
            self.last_error = "" if has_ref else "ComfyUI has no %s node" % REF_NODE
            return names
        except Exception as e:  # noqa: BLE001 - unknown inventory
            self.last_error = ("%s: %s" % (type(e).__name__, e))[:200]
            return None

    def _knows(self, pid):
        """-> False when this ComfyUI has the job neither running nor waiting; True when it has, or cannot say."""
        try:
            q = json.loads(self._get("/queue", 30).decode("utf-8"))
            return any(pid in j for j in q["queue_running"] + q["queue_pending"])
        except Exception:  # noqa: BLE001
            return True

    def _wait(self, pid, deadline, timeout):
        """-> the finished /history entry, or raises EngineTimeout (after /interrupt), or EngineDown when ComfyUI no
        longer has the job (it restarted). One or two failed polls in a row are waited out: the job is still drawing."""
        failed = lost = 0
        while True:
            if time.monotonic() > deadline:
                try:
                    self._post_json("/interrupt", {}, 10)
                except Exception:  # noqa: BLE001
                    pass
                raise EngineTimeout("timed out after %ss" % timeout)
            time.sleep(POLL_S)
            try:
                hist = json.loads(self._get("/history/" + pid, 30).decode("utf-8")).get(pid)
                failed = 0
            except (OSError, ValueError, http.client.HTTPException):
                failed += 1
                if failed >= POLL_TRIES:
                    raise
                continue
            st = (hist or {}).get("status") or {}
            if st.get("completed") or st.get("status_str") == "error":
                return hist
            lost = lost + 1 if hist is None and not self._knows(pid) else 0
            if lost >= POLL_TRIES:
                raise EngineDown("ComfyUI no longer has the job (it restarted)")

    @staticmethod
    def _failure(hist, what):
        st = hist.get("status") or {}
        if st.get("completed"):
            return None
        msgs = [m[1] for m in st.get("messages", []) if m and m[0] == "execution_error"]
        why = (msgs[0].get("node_type", "") + ": " + str(msgs[0].get("exception_message", ""))) if msgs else "error"
        return _err(500, "RenderPool: ComfyUI failed the %s: %s" % (what, why[:400]))

    def run_image(self, endpoint, body, timeout):
        """txt2img / img2img in A1111's request and reply shape, drawn with FLUX 3 Klein."""
        try:
            d = json.loads(body.decode("utf-8") if isinstance(body, bytes) else body)
            unet = d["model"]
            w, h = int(d.get("width") or 1024), int(d.get("height") or 1024)
            steps = int(d.get("steps") or default_image_steps(unet))
            seed = d.get("seed")
            seed = int(seed) if seed is not None and int(seed) >= 0 else int(time.time() * 1000)
            prompt = str(d.get("prompt") or "")
            inits = (d.get("init_images") or []) if endpoint == "img2img" else []
            refs = list(inits[1:]) + list(d.get("moodboard_images") or [])
            # Draw Things callers send `strength`; it was ignored here (0.75 kept a quarter of the canvas)
            ds = d.get("denoising_strength") if d.get("denoising_strength") is not None else d.get("strength")
            denoise = float(ds if ds is not None else 0.75)
            mask_b64 = d.get("mask") if endpoint == "img2img" and d.get("mask") not in (None, "") else None
            mask_invert = d.get("inpainting_mask_invert") not in (None, 0, False, "0")
            if mask_b64 and not inits:
                return _err(400, "RenderPool: a mask needs a starting picture (init_images[0])")
            if not 0.0 < denoise <= 1.0:
                return _err(400, "RenderPool: denoising_strength must be above 0 and at most 1")
            if refs and image_family(unet) == "zimage":
                return _err(400, "RenderPool: Z-Image Turbo takes no reference pictures (moodboard_images)")
        except (ValueError, KeyError, TypeError) as e:
            return _err(400, "RenderPool: bad picture request: %s" % e)
        deadline = time.monotonic() + float(timeout)
        tag = uuid.uuid4().hex[:12]
        try:
            def up(b64, n):
                try:
                    return self._put_b64(b64, "image", n, "renderpool-%s-%s%%s" % (tag, n), "", strip=True)
                except self._BadB64:
                    return None
            init_name = None
            if inits:
                init_name = up(inits[0], "init")
                if not init_name:
                    return _err(400, "RenderPool: init_images[0] is not a png/jpeg/webp picture")
            mask_name = None
            if mask_b64:
                mask_name = up(mask_b64, "mask")
                if not mask_name:
                    return _err(400, "RenderPool: mask is not a png/jpeg/webp picture")
            ref_names = []
            for i, r in enumerate(refs):
                n = up(r, "ref%d" % i)
                if not n:
                    return _err(400, "RenderPool: reference picture %d is not a png/jpeg/webp picture" % i)
                ref_names.append(n)
            g = build_image_graph(unet, prompt, w, h, steps, seed, init_name, denoise, ref_names,
                                  prefix="renderpool/" + tag, mask_name=mask_name, mask_invert=mask_invert)
            try:
                pid = json.loads(self._post_json("/prompt", {"prompt": g, "client_id": tag}, 60).decode("utf-8"))["prompt_id"]
            except urllib.error.HTTPError as e:
                return e.code, "application/json", e.read()
            hist = self._wait(pid, deadline, timeout)
            bad = self._failure(hist, "picture")
            if bad:
                return bad
            ims = [f for n in (hist.get("outputs") or {}).values() for f in n.get("images", [])
                   if str(f.get("filename", "")).endswith(".png")]
            if not ims:
                return _err(500, "RenderPool: ComfyUI finished but saved no picture")
            out = []
            for f in ims[:1]:
                q = urllib.parse.urlencode({"filename": f["filename"], "subfolder": f.get("subfolder", ""),
                                            "type": f.get("type", "output")})
                out.append(base64.b64encode(self._get("/view?" + q, 120)).decode("ascii"))
            info = {"seed": seed, "steps": steps, "width": snap32(w), "height": snap32(h), "model": unet,
                    "engine": "comfyui"}
            return 200, "application/json", json.dumps({"images": out, "parameters": {}, "info": json.dumps(info)}).encode("utf-8")
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError):
                return e.code, "application/json", e.read()
            raise EngineDown("ComfyUI not answering: %s" % e)

    def interrupt(self):
        """POST /interrupt: ComfyUI stops the prompt it is executing; run()'s poll then sees it end early."""
        try:
            self._post_json("/interrupt", {}, 5)
            return True
        except Exception:  # noqa: BLE001
            return None

    def _queue_mp4(self, g, tag, deadline, timeout):
        """Queue graph g, wait, fetch the mp4 it saved -> (mp4 bytes, None) or (None, an error reply)."""
        try:
            pid = json.loads(self._post_json("/prompt", {"prompt": g, "client_id": tag}, 60).decode("utf-8"))["prompt_id"]
        except urllib.error.HTTPError as e:
            return None, (e.code, "application/json", e.read())
        hist = self._wait(pid, deadline, timeout)
        bad = self._failure(hist, "clip")
        if bad:
            return None, bad
        vids = [f for n in (hist.get("outputs") or {}).values() for k in ("videos", "images", "gifs")
                for f in n.get(k, []) if str(f.get("filename", "")).endswith(".mp4")]
        if not vids:
            return None, _err(500, "RenderPool: ComfyUI finished but saved no mp4")
        v = vids[0]
        q = urllib.parse.urlencode({"filename": v["filename"], "subfolder": v.get("subfolder", ""),
                                    "type": v.get("type", "output")})
        return self._get("/view?" + q, 120), None

    def _clip_graph(self, fam, d, tag, start_name, end_name, ref_names=()):
        """-> (graph, fps) for one clip of family fam from a request dict d, or raises ValueError (a 400)."""
        unet = d["model"]
        w, h = int(d.get("width") or 832), int(d.get("height") or 480)
        frames = int(d.get("num_frames") or 33)
        seed = d.get("seed")
        seed = int(seed) if seed is not None and int(seed) >= 0 else int(time.time())
        prompt = str(d.get("prompt") or "")
        prefix = "renderpool/" + tag
        if fam in WAN_DEFAULTS:
            if fam == "wan21_t2v" and start_name:
                raise ValueError("Wan 2.1 T2V 1.3B is text-to-video: send it to txt2img without init_images")
            if fam == "wan21_i2v" and not start_name:
                raise ValueError("Wan 2.1 I2V needs a start picture (img2img init_images[0])")
            cfg = d.get("guidance_scale", d.get("cfg_scale"))
            return build_wan_graph(fam, unet, prompt, w, h, frames, seed, steps=d.get("steps"),
                                   cfg=float(cfg) if cfg is not None else None,
                                   shift=float(d["shift"]) if d.get("shift") is not None else None,
                                   negative=d.get("negative_prompt") or None, start_name=start_name,
                                   end_name=end_name, fps=d.get("fps"), prefix=prefix)
        if fam == "ltx":
            return build_ltx_graph(unet, prompt, w, h, frames, seed, start_name, negative=d.get("negative_prompt") or None,
                                   fps=d.get("fps"), prefix=prefix)
        if fam == "h3_fl2va":
            return build_fl2va_graph(unet, prompt, w, h, frames, seed, start_name, end_name, prefix), FPS
        if fam == "h3":
            return build_graph(unet, prompt, w, h, frames, seed, prefix=prefix,
                               image_names=list(([start_name] if start_name else [])) + list(ref_names)), FPS
        raise ValueError("model %s has no clip recipe on this ComfyUI box yet" % unet)

    def run_dt_clip(self, endpoint, body, timeout, fam):
        """A clip asked the Draw Things way (txt2img / img2img + num_frames): init_images[0] is the start picture,
        last_frame the end picture (Fun InP, FL2VA). Answered like Draw Things: {"images": [one png per frame]}."""
        if not self.ffmpeg:
            return _err(500, "RenderPool: ffmpeg not found on the RenderPool machine (needed to unpack ComfyUI's mp4)")
        try:
            d = json.loads(body.decode("utf-8") if isinstance(body, bytes) else body)
            d["model"]
        except (ValueError, KeyError, TypeError) as e:
            return _err(400, "RenderPool: bad clip request: %s" % e)
        inits = (d.get("init_images") or []) if endpoint == "img2img" else []
        deadline = time.monotonic() + float(timeout)
        tag = uuid.uuid4().hex[:12]
        try:
            def up(b64, n):
                return self._put_b64(b64, "image", n, "renderpool-%s-%s%%s" % (tag, n), "%s is not a png/jpeg/webp picture" % n,
                                     strip=True)
            try:
                start = up(inits[0], "init") if inits else None
                end = up(d["last_frame"], "last") if d.get("last_frame") else None
                g, fps = self._clip_graph(fam, d, tag, start, end)
            except (ValueError, TypeError, KeyError) as e:
                return _err(400, "RenderPool: %s" % e)
            mp4, bad = self._queue_mp4(g, tag, deadline, timeout)
            if bad:
                return bad
            try:
                pngs = mp4_to_pngs(self.ffmpeg, mp4)
            except (subprocess.SubprocessError, ValueError) as e:
                return _err(500, "RenderPool: could not unpack ComfyUI's mp4: %s" % str(e)[:200])
            if not pngs:
                return _err(500, "RenderPool: the mp4 ComfyUI saved has no frames")
            info = {"frames": len(pngs), "fps": fps, "model": d["model"], "engine": "comfyui", "family": fam}
            return 200, "application/json", json.dumps({"images": pngs, "parameters": {}, "info": json.dumps(info)}).encode("utf-8")
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError):
                return e.code, "application/json", e.read()
            raise EngineDown("ComfyUI not answering: %s" % e)

    def run_wan_video(self, body, timeout, fam):
        """A Wan or LTX clip on /v1/video/generations: first_frame (or ref_images[0]) is the start picture, last_frame the
        end (Fun InP). Answered in the mlx-serve shape (raw rgb24 frames; LTX adds its sound)."""
        if not self.ffmpeg:
            return _err(500, "RenderPool: ffmpeg not found on the RenderPool machine (needed to unpack ComfyUI's mp4)")
        try:
            d = json.loads(body.decode("utf-8") if isinstance(body, bytes) else body)
            d["model"]
        except (ValueError, KeyError, TypeError) as e:
            return _err(400, "RenderPool: bad clip request: %s" % e)
        if d.get("ref_audios") or d.get("continue_from") is not None or len(d.get("ref_images") or []) > 1:
            return _err(400, "RenderPool: a Wan clip takes a start and/or end picture only")
        deadline = time.monotonic() + float(timeout)
        tag = uuid.uuid4().hex[:12]
        try:
            def up(b64, n):
                return self._put_b64(b64, "image", n, "renderpool-%s-%s%%s" % (tag, n), "%s is not a png/jpeg/webp picture" % n,
                                     wrap=False)
            try:
                first = d.get("first_frame") or (d.get("ref_images") or [None])[0]
                start = up(first, "first_frame") if first else None
                end = up(d["last_frame"], "last_frame") if d.get("last_frame") else None
                g, fps = self._clip_graph(fam, d, tag, start, end)
            except (ValueError, TypeError, KeyError) as e:
                return _err(400, "RenderPool: %s" % e)
            mp4, bad = self._queue_mp4(g, tag, deadline, timeout)
            if bad:
                return bad
            try:
                raw, vw, vh, n, pcm, ch = decode_mp4(self.ffmpeg, mp4)
            except (subprocess.SubprocessError, ValueError) as e:
                return _err(500, "RenderPool: could not unpack ComfyUI's mp4: %s" % str(e)[:200])
            if not n:
                return _err(500, "RenderPool: the mp4 ComfyUI saved has no frames")
            out = {"created": int(time.time()), "frames": n, "width": vw, "height": vh, "fps": fps, "format": "rgb24",
                   "data": base64.b64encode(raw[:n * vw * vh * 3]).decode("ascii")}
            if pcm and fam == "ltx":   # LTX makes sound; Wan clips are silent
                out.update({"audio_sample_rate": AUDIO_RATE, "audio_channels": ch, "audio_format": "pcm_s16le",
                            "audio_data": base64.b64encode(pcm).decode("ascii")})
            return 200, "application/json", json.dumps(out).encode("utf-8")
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError):
                return e.code, "application/json", e.read()
            raise EngineDown("ComfyUI not answering: %s" % e)

    def run(self, endpoint, body, timeout):
        if endpoint not in self.ENDPOINTS:
            return _err(404, "RenderPool: box %s has no %s" % (self.box.get("name"), endpoint))
        try:
            fam = video_family(json.loads(body.decode("utf-8") if isinstance(body, bytes) else body).get("model"))
        except (ValueError, AttributeError, TypeError):
            fam = None
        if endpoint in ("txt2img", "img2img"):
            if fam:
                return self.run_dt_clip(endpoint, body, timeout, fam)
            try:
                m = str(json.loads(body.decode("utf-8") if isinstance(body, bytes) else body).get("model")).lower()
            except (ValueError, AttributeError, TypeError):
                m = ""
            # a clip file video_family has no recipe for: refuse, never a FLUX graph. a Wan-family
            # id ("wan" + a digit or separator, at the start or after a non-alphanumeric), not any id containing "wan"
            if re.search(r"(^|[^a-z0-9])wan[0-9._-]", m):
                return _err(400, "RenderPool: %s is a clip model this engine has no recipe for" % m)
            return self.run_image(endpoint, body, timeout)
        if fam in WAN_DEFAULTS or fam == "ltx":
            return self.run_wan_video(body, timeout, fam)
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
            first, last, prev = d.get("first_frame"), d.get("last_frame"), d.get("continue_from")
            ctx_len = int(d.get("continue_frames") or DEFAULT_CONTEXT)
        except (ValueError, KeyError, TypeError) as e:
            return _err(400, "RenderPool: bad clip request: %s" % e)
        if not isinstance(imgs, list) or not isinstance(auds, list):
            return _err(400, "RenderPool: ref_images and ref_audios must be lists")
        if len(imgs) > MAX_REF_IMAGES or len(auds) > MAX_REF_AUDIOS:
            return _err(400, "RenderPool: at most %d ref_images and %d ref_audios" % (MAX_REF_IMAGES, MAX_REF_AUDIOS))
        if d.get("ref_videos"):
            return _err(400, "RenderPool: ref_videos is not supported yet")
        if fam == "h3_fl2va" and (auds or prev is not None or len(imgs) > 1):
            return _err(400, "RenderPool: H3 FL2VA takes a first and/or last frame only (no ref_audios, continue_from, "
                             "or more than one ref_images)")
        if prev is not None and first:
            return _err(400, "RenderPool: continue_from already fixes the first frames; drop first_frame")
        if ctx_len not in CONTEXT_LENGTHS:
            return _err(400, "RenderPool: continue_frames must be one of %s" % ", ".join(map(str, CONTEXT_LENGTHS)))
        deadline = time.monotonic() + float(timeout)
        tag = uuid.uuid4().hex[:12]
        try:
            def put(b64, kind, label, i):
                return self._put_b64(b64, kind, label, "renderpool-%s-%s%d%%s" % (tag, kind, i),
                                     "%s is not a %s file this engine reads" % (label, kind))
            try:
                img_names = [put(b, "image", "ref_images[%d]" % i, i) for i, b in enumerate(imgs)]
                aud_names = [put(b, "audio", "ref_audios[%d]" % i, i) for i, b in enumerate(auds)]
                extras = {}
                if first:
                    extras["first_name"] = put(first, "image", "first_frame", 90)
                if last:
                    extras["last_name"] = put(last, "image", "last_frame", 91)
                if prev is not None:
                    mp4, has_audio = tail_mp4(self.ffmpeg, prev, ctx_len)
                    extras.update(ctx_name=self._upload(mp4, "renderpool-%s-continue.mp4" % tag, 120), ctx_len=ctx_len,
                                  ctx_audio=has_audio)
            except (ValueError, TypeError, KeyError) as e:
                return _err(400, "RenderPool: %s" % e)
            except subprocess.SubprocessError as e:
                return _err(400, "RenderPool: could not cut the tail of continue_from: %s" % str(e)[:200])
            g = build_graph(unet, prompt, w, h, frames, seed, prefix="renderpool/" + tag,
                            image_names=img_names, audio_names=aud_names, **extras)
            try:
                pid = json.loads(self._post_json("/prompt", {"prompt": g, "client_id": tag}, 60).decode("utf-8"))["prompt_id"]
            except urllib.error.HTTPError as e:
                return e.code, "application/json", e.read()
            hist = self._wait(pid, deadline, timeout)
            bad = self._failure(hist, "clip")
            if bad:
                return bad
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
            # give the memory back to other engines on the same machine (GGUF = the small-machine recipe); a
            # full-size box keeps its models loaded so the next clip skips the load
            if str(unet).lower().endswith(".gguf"):
                try:
                    self._post_json("/free", {"unload_models": True, "free_memory": True}, 15)
                except Exception:  # noqa: BLE001
                    pass
