# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Box status: a box in no pool shows `OFF` with its reason, who and date, or `RETIRED`; `DOWN` is kept for a box in
  a pool whose probe fails. `ctl pool ... --reason --by`, `ctl retire`, `ctl unretire`; `down_since` and `last_jobs`
  on `GET /renderpool/api/boxes`.
- `comfyui`: picture edits take a mask (`mask`, `inpainting_mask_invert`) and read `strength` when
  `denoising_strength` is absent.
- Video engines: `comfyui` (MiniMax H3 reference-to-video with sound, GGUF build, on a ComfyUI box) and
  `mlxserve` (video models on an mlx-serve server; base URL `mlxserve_url`, optional `mlxserve_lock`).
  Both take jobs on `POST /v1/video/generations`; an engine declares its endpoints with `ENDPOINTS`, so
  clips and pictures never cross.
- Async jobs: `Prefer: respond-async` answers `202` with the item number at once; collect the answer at
  `GET /renderpool/api/result/<item>`. Always keyed, kept `async_keep_s` (default 24 h), never run twice;
  after a restart an unstarted async job keeps its place.
- `machine` box field: boxes on the same machine run one job at a time between them.
- `models_dir` box field for Draw Things' headless gRPC server (no app checks or relaunch).
- `licensed_families`: new files from a model family you already licensed are cleared automatically.
- Playable videos: a kept clip is stored as `clip.mp4` (with sound) via ffmpeg and served with HTTP Range;
  without ffmpeg the frames are kept as before.
- Gallery page (`/renderpool/gallery`) with mine/API, kind, seat and project filters.
- `keep_forever_for` sources (the page form) are stored in `outputs/mine/` and never autocleared;
  `clear-history` takes a scope (`all`, `mine`, `others`).
- Engines page: drag (or ▲ ▼) to reorder, rename an idle engine, a Machine field, a color key; History rows
  show the model and who sent the job.
- `model_map` keys may be `"org/model"` ids.
- `dt-grpc-bridge`: img2img masks (`mask`, `mask_blur`, `inpainting_mask_invert`), video `num_frames` and
  `fps`, and a separate silence window for video jobs (`DT_BRIDGE_VIDEO_STALL_S`, 900 s).

- `comfyui` engine draws pictures and clips the Draw Things way: `txt2img`/`img2img` with a picture model
  (FLUX.2 klein 4B, FLUX 3 Klein, Z-Image Turbo) answer A1111's `{"images": [...]}`; the same endpoints with a
  clip model plus `num_frames`/`fps` make a clip (Wan 2.1 I2V 14B / T2V 1.3B / Fun-InP 1.3B, Wan 2.2 TI2V 5B,
  MiniMax H3 FL2VA first/last frame, LTX-2.3 22B distilled with sound). The recipe is picked by the model
  file's name. A full-size (non-GGUF) H3 runs ComfyUI's own template recipe and keeps its models loaded.
- Several reference pictures (up to 9) and sounds (up to 3), `first_frame` / `last_frame`, and `continue_from`
  (continue a clip from its tail) on video jobs. Routing is needs-aware: a job that uses one of these goes
  only to an engine that honors it, never to one that would silently drop it.
- Cancel a **running** job: `cancel {"item": N}` (page ✕ on a Running row, `ctl cancel N`) tells its box to stop
  drawing; the job ends `canceled` within seconds and the box takes the next job. Engines gain an optional
  `interrupt()`; dt-grpc-bridge gains `POST /sdapi/v1/interrupt` (cancels the gRPC stream). A group cancel still
  leaves its running job to finish.
- History and Gallery cards show when each picture was made in one line (`#id · 6:12 PM`, with the date when it
  is not today); everything else moved behind an **ⓘ** on the picture. Works by tap on a phone, not hover only.
- `reply_file_min_bytes` (default 4 MB): a kept reply that big or bigger is stored as a file next to the
  database instead of a SQLite row, so a large clip no longer stalls every caller behind the broker lock.
- `dt-grpc-bridge`: `moodboard_weight` (0-2, one number or one per picture); a stream that keeps sending but
  never advances for `DT_BRIDGE_NO_PROGRESS_S` (300 s, 0 = off) is canceled and answered 503 + `X-Box-Down`
  so RenderPool requeues it; a video job gets the video silence window as its no-progress floor for the whole job.
- `faults.log` beside the database: when, where and why something failed. It never holds a prompt or a reply, and
  stays under about 256 KB.

### Changed

- The page calls boxes "Engines" (one machine can run several engines). The API and config still say box.
- `keep_copies_for` accepts `"*"` for every source.
- A clip model sent to a picture endpoint (or a picture model sent to the video endpoint) of an engine that
  cannot draw it is refused with a 422 naming the right endpoint (`KIND_ENDPOINTS`).
- A request pinned to a box known to be offline is refused at once (503) instead of waiting in the queue.

### Fixed

- Start: RenderPool no longer waits for a lookup of the computer's own full name before it listens. Where name
  lookups are slow, that delayed the start by many seconds.
- RenderPool starts when a listen address does not exist yet (for example a VPN address right after a reboot): it
  serves on the others and adds the missing one when it appears. Before, it exited.
- `comfyui`: an edit at denoise 1 keeps the starting picture as a reference; a missing or failed output is reported
  as an error.
- `clear-history` also deletes the kept reply files of the rows it removes.
- `mlxserve`: after a job, one model that fails to reload no longer stops the others from reloading.
- `model_map` refuses `.`, `..` and names that start with `-`.
- An unexpected error in a job's thread fails that job with a 500 and frees its box. Before, the caller waited and the
  box stayed busy until a restart.
- A full or locked database at the end of a job no longer strands the caller: the reply goes out and the write is
  tried again. A new job gets `503` with `Retry-After` instead of a cut connection.
- A change of the system clock no longer pauses box checks, ends a ComfyUI job early or drops a kept reply.
- Each box is checked in its own thread, so one hung ssh command does not hold up the others.
- `comfyui`: one or two missed polls no longer draw a job again, and a job lost in a ComfyUI restart is queued again.
- When the RenderPool machine has no free port or file, the box is not marked down and the job keeps its attempts.

## [0.1.0] - 2026-11-08

First public release.

### Added

- One queue in front of several image/video machines, speaking the A1111-style HTTP API
  (`GET /`, `POST /sdapi/v1/txt2img`, `POST /sdapi/v1/img2img`) that Draw Things serves.
- Image and video pools with a per-machine checkbox; routing to a free, online, on-AC box that holds
  the exact model file (or a mapped equivalent).
- Boxes screen: add, edit and remove machines from the web page; local and ssh-tunneled boxes,
  macOS and Windows power checks, Draw Things relaunch and "needs you" detection.
- Cleared-model allow-list with a required license note per model; test tier for other models from
  RenderPool's own page.
- History with thumbnails, autoclear, and full copies for chosen sources.
- Optional request headers: source, group, label, backend pin, idempotency key, seat, priority,
  max wait. Collect a result later with `GET /renderpool/api/result/<item>`; re-sort the queue with `bump`.
- Settings tab, applied live and saved to the config file.
- `renderpool.py ctl` command line over the same JSON API.
- `dt-grpc-bridge/`: an optional A1111-style HTTP front for Draw Things in gRPC mode, including
  moodboard images. Its Draw Things protocol files (GPL-3.0) are downloaded by `setup.sh`.
- Works with any app serving the A1111-style API: AUTOMATIC1111, Forge, SD.Next, stable-diffusion.cpp
  `sd-server`, KoboldCpp, Draw Things (README "Works with"). An app with no page at `/` (404) still
  counts as up.
- Linux boxes (`"os": "linux"`), with a sysfs on-AC check for Linux laptops.
- Optional password (`password` setting or `RENDERPOOL_PASSWORD`): Bearer header, a password header,
  or a page login cookie.
- Stalled Draw Things jobs move on: `dt-grpc-bridge` cancels a request that has been silent for
  `DT_BRIDGE_STALL_S` (120 s) and answers 503 + `X-Box-Down`; RenderPool requeues the job and that box
  sits out one `down_retry_s`.
- Packaging (`pyproject.toml`, `renderpool` command), launchd and systemd examples, CI on Linux and
  macOS for Python 3.9-3.13.
