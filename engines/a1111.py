"""A1111-style API engine: Draw Things' HTTP API, and stable-diffusion.cpp's sd-server.

GET / answers when the API is up; POST /sdapi/v1/txt2img|img2img draws. Models:
- app "drawthings": the *.ckpt files in Draw Things' Models folder, listed with the argv from
  boxes.commands() (a local ls, or the same over the box's ssh).
- any other app: GET /sdapi/v1/sd-models. UNVERIFIED that sd-server serves this endpoint.
"""
import json
import os
import socket
import urllib.error
import urllib.request

import boxes
from engines import BoxSaysDown, EngineDown, EngineTimeout


def _is_timeout(e):
    return isinstance(e, socket.timeout) or isinstance(getattr(e, "reason", None), socket.timeout)


class A1111Engine(object):
    # continue_from = the previous clip's last frame as the start picture (an I2V video model)
    FEATURES = {"txt2img": frozenset(("continue",)), "img2img": frozenset(("continue",))}
    def __init__(self, base_url, box, run_cmd=None, dt_models_dir=None):
        self.base_url = base_url.rstrip("/")
        self.box = box
        self.run_cmd = run_cmd
        self.dt_models_dir = dt_models_dir or boxes.DT_MODELS_DIR
        self.last_error = ""

    def is_up(self, timeout):
        try:
            with urllib.request.urlopen(self.base_url + "/", timeout=timeout) as r:
                r.read()
                return r.status == 200
        except urllib.error.HTTPError as e:
            # the server answered: some apps (API-only servers) have no page at "/" and say 404
            return e.code < 500
        except Exception:  # noqa: BLE001 - any other failure means "not answering"
            return False

    def list_models(self):
        try:
            if self.box.get("app") == "drawthings":
                argv = boxes.commands(self.box, self.dt_models_dir)["models"]
                if self.run_cmd is None:
                    raise OSError("no command runner")
                rc, out = self.run_cmd("models", argv, 30)
                if rc != 0:
                    raise OSError("model list command exited %d" % rc)
                models = set(os.path.basename(x.strip()) for x in out.splitlines() if x.strip().endswith(".ckpt"))
            else:
                with urllib.request.urlopen(self.base_url + "/sdapi/v1/sd-models", timeout=10) as r:
                    listing = json.loads(r.read().decode("utf-8"))
                if not isinstance(listing, list):
                    raise ValueError("sd-models did not return a list")
                models = set()
                for m in listing:
                    if isinstance(m, dict):
                        name = m.get("filename") or m.get("model_name") or m.get("title") or ""
                        if name:
                            models.add(os.path.basename(name))
            self.last_error = ""
            return models
        except Exception as e:  # noqa: BLE001 - unknown inventory
            self.last_error = ("%s: %s" % (type(e).__name__, e))[:200]
            return None

    def interrupt(self):
        """POST /sdapi/v1/interrupt (dt-grpc-bridge, A1111). -> True stopped / False idle / None cannot."""
        req = urllib.request.Request(self.base_url + "/sdapi/v1/interrupt", data=b"{}",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                raw = r.read()
        except Exception:  # noqa: BLE001 - 404 (Draw Things in HTTP mode), refused, timeout: cannot stop
            return None
        try:
            d = json.loads(raw.decode("utf-8")) if raw.strip() else None
        except (ValueError, UnicodeDecodeError):
            return None
        if isinstance(d, dict) and "interrupted" in d:
            return bool(d["interrupted"])   # dt-grpc-bridge says whether a job was running
        if d is None or d == {}:
            return True                     # a plain A1111 server: 200 with an empty body
        return None                         # an answer we cannot read as "stopped": do not claim it

    def run(self, endpoint, body, timeout):
        if b'"continue_from"' in (body if isinstance(body, bytes) else body.encode("utf-8")):
            try:
                endpoint, body = continue_as_start(body)
            except ValueError as e:
                return 400, "application/json", json.dumps({"error": "RenderPool: %s" % e}).encode("utf-8")
        req = urllib.request.Request(self.base_url + "/sdapi/v1/" + endpoint, data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.headers.get("Content-Type") or "application/json", r.read()
        except urllib.error.HTTPError as e:
            if e.code == 503 and e.headers.get("X-Box-Down"):
                # the box (e.g. dt-grpc-bridge: Draw Things unreachable or stalled) says IT is down:
                # requeue the job like a refused connection, rather than failing it to the caller
                raise BoxSaysDown("box says down: %s" % e.read()[:200].decode("utf-8", "replace"))
            return e.code, e.headers.get("Content-Type") or "application/json", e.read()
        except Exception as e:  # noqa: BLE001 - refused / reset / unreachable = down
            if _is_timeout(e):
                raise EngineTimeout("timed out after %ss" % timeout)
            raise EngineDown("%s: %s" % (type(e).__name__, getattr(e, "reason", e)))


def png_rgb24(raw, w, h):
    """-> a PNG (bytes) of one rgb24 frame, standard library only."""
    import struct
    import zlib
    rows = b"".join(b"\x00" + raw[y * w * 3:(y + 1) * w * 3] for y in range(h))

    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def continue_as_start(body):
    """continue_from on Draw Things -> ("img2img", body) with the previous clip's LAST frame as init_images[0]
    and denoising_strength 1.0 (an I2V model keeps its start picture only at full strength: GUIDE.md "Video").
    continue_from is the previous clip's answer: {"images": [base64 png, ...]} (Draw Things) or a video answer
    {"data": base64 rgb24, "width", "height", "frames"}. Raises ValueError on anything else."""
    import base64
    d = json.loads(body)
    prev = d.pop("continue_from", None)
    if not isinstance(prev, dict):
        raise ValueError("continue_from must be the previous clip's answer (an object)")
    if isinstance(prev.get("images"), list) and prev["images"]:
        last = prev["images"][-1]
    elif prev.get("data"):
        w, h = int(prev["width"]), int(prev["height"])
        raw = base64.b64decode(prev["data"])
        n = len(raw) // (w * h * 3) if w and h else 0
        if n < 1:
            raise ValueError("continue_from has no frames")
        last = base64.b64encode(png_rgb24(raw[(n - 1) * w * h * 3:n * w * h * 3], w, h)).decode("ascii")
    else:
        raise ValueError("continue_from needs the previous answer's images (Draw Things) or data (video)")
    if d.get("init_images"):
        raise ValueError("continue_from already sets the start picture; drop init_images")
    d["init_images"] = [last]
    d.setdefault("denoising_strength", 1.0)
    return "img2img", json.dumps(d).encode("utf-8")
