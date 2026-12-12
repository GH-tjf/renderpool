"""mlx-serve engine: video clips on an mlx-serve server (Apple-silicon MLX), as a RenderPool box.

Why: a clip sent straight to the engine could start while RenderPool runs a Draw Things job on the same machine.
As a RenderPool box (with a "machine" shared with the Draw Things box) a clip is queued like any other job and
the two never run at once.

- is_up: GET /v1/models answers with a list AND the optional engine lock is free. While another job holds the
  lock this box reads as down, so RenderPool gives it nothing (no attempt is burned).
- list_models: the video models mlx-serve knows (capabilities has "video", or a known video family in the id).
- run("video", body): runs mlxserve_job.py, under the engine lock when one is configured. The job evicts every
  other resident model, loads the clip's model, POSTs /v1/video/generations, then puts back the models that were
  resident before. The whole job runs in its own process group, so a timeout kills wrapper and job together.

base_url: RenderPool's "mlxserve_url" setting, else http://127.0.0.1:<the box's local_port>.

Engine lock (optional, off by default; RenderPool's "mlxserve_lock" setting): a script shared with other jobs
that use the same engine, so a clip never evicts their models mid-run. It is called as
    <lock> status                         exit 0 = free
    <lock> run --skip <label> -- <argv>   run argv while holding the lock; exit 75 = held by another job
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

from engines import BoxSaysDown, EngineDown, EngineTimeout

HERE = os.path.dirname(os.path.abspath(__file__))
JOB = os.path.join(HERE, "mlxserve_job.py")
VIDEO_HINTS = ("minimax-h3", "ltx", "wan2", "wan-2", "hunyuanvideo", "video")
RESTORE_ALLOWANCE_S = 1200   # after the clip: reloading the models that were resident before
LOCK_LABEL = "renderpool-video"
LOCK_BUSY_RC = 75            # the lock script: held by another job
DOWN_RC, TIMEOUT_RC = 3, 4   # mlxserve_job.py


def _err(status, text):
    return status, "application/json", json.dumps({"error": text}).encode("utf-8")


class MlxServeEngine(object):
    ENDPOINTS = ("video",)
    KIND_ENDPOINTS = {"video": ("video",)}   # clips only: a picture model is never sent here

    def __init__(self, base_url, box, run_cmd=None, dt_models_dir=None):
        self.base_url = base_url.rstrip("/")
        self.box = box
        self.last_error = ""
        self.mutex = ""           # set by RenderPool (cfg mlxserve_lock); "" = no lock

    def lock_free(self):
        """-> True when no other job holds the engine lock (or no lock is configured)."""
        if not self.mutex:
            return True
        try:
            rc = subprocess.call(["/bin/sh", self.mutex, "status"], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return rc == 0

    def is_up(self, timeout):
        try:
            with urllib.request.urlopen(self.base_url + "/v1/models", timeout=timeout) as r:
                ok = r.status == 200 and isinstance(json.loads(r.read().decode("utf-8")).get("data"), list)
        except Exception:  # noqa: BLE001 - any failure means "not answering"
            return False
        if ok and not self.lock_free():
            self.last_error = "the engine lock is held by another job"
            return False
        return ok

    def list_models(self):
        try:
            with urllib.request.urlopen(self.base_url + "/v1/models", timeout=10) as r:
                data = json.loads(r.read().decode("utf-8")).get("data")
            if not isinstance(data, list):
                raise ValueError("/v1/models has no data list")
            out = set()
            for m in data:
                if not isinstance(m, dict) or not isinstance(m.get("id"), str):
                    continue
                caps = m.get("capabilities") if isinstance(m.get("capabilities"), list) else []
                low = m["id"].lower()
                if "video" in caps or any(h in low for h in VIDEO_HINTS):
                    out.add(m["id"])
            self.last_error = ""
            return out
        except Exception as e:  # noqa: BLE001 - unknown inventory
            self.last_error = ("%s: %s" % (type(e).__name__, e))[:200]
            return None

    def run(self, endpoint, body, timeout):
        if endpoint not in self.ENDPOINTS:
            return _err(404, "RenderPool: box %s runs video clips only" % self.box.get("name"))
        tmp = tempfile.mkdtemp(prefix="renderpool-mlx-")
        try:
            src = os.path.join(tmp, "body.json")
            with open(src, "wb") as f:
                f.write(body)
            job = [sys.executable, "-I", JOB, self.base_url, src, os.path.join(tmp, "out"), str(float(timeout))]
            argv = (["/bin/sh", self.mutex, "run", "--skip", LOCK_LABEL, "--"] + job) if self.mutex else job
            p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                 start_new_session=True)
            try:
                _, err = p.communicate(timeout=float(timeout) + RESTORE_ALLOWANCE_S)
            except subprocess.TimeoutExpired:
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(p.pid, sig)
                    except OSError:
                        pass
                    try:
                        p.wait(timeout=10)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                raise EngineTimeout("timed out after %ss" % timeout)
            tail = (err or b"")[-300:].decode("utf-8", "replace").strip()
            if p.returncode == LOCK_BUSY_RC and not os.path.exists(os.path.join(tmp, "out.meta")):
                raise BoxSaysDown("the engine lock is held by another job")
            if p.returncode == DOWN_RC:
                raise EngineDown(tail or "mlx-serve not answering")
            if p.returncode == TIMEOUT_RC:
                raise EngineTimeout("timed out after %ss" % timeout)
            try:
                with open(os.path.join(tmp, "out.meta")) as f:
                    meta = json.load(f)
                with open(os.path.join(tmp, "out.body"), "rb") as f:
                    raw = f.read()
            except (OSError, ValueError):
                return _err(500, "RenderPool: the clip job ended (exit %s) with no answer: %s" % (p.returncode, tail))
            return int(meta.get("status") or 500), meta.get("ctype") or "application/json", raw
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
