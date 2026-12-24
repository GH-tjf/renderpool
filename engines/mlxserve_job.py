#!/usr/bin/env python3
"""One video clip on mlx-serve, run by engines/mlxserve.py (under its engine lock, if any). Stdlib only.

    mlxserve_job.py <base_url> <body.json> <out prefix> <timeout seconds>

1. Read which models are resident (GET /v1/models, loaded=true).
2. Evict every other resident model and load the clip's model, back to back with no reading in between
   (an emptied engine may reload its default model on any probe within ~30 s).
3. POST /v1/video/generations. A 503 out-of-memory is retried after evicting again (up to MAX_OOM times).
4. ALWAYS put back the models that were resident before, and unload the clip's model if it was not.
Writes <out>.meta ({"status", "ctype"}) and <out>.body. Exit: 0 an HTTP answer was written | 3 engine not
answering | 4 the clip timed out.
"""
import json
import sys
import time
import urllib.error
import urllib.request

MAX_OOM = 2
OOM_WAIT_S = 30
LOAD_TIMEOUT_S = 900


def call(base, path, body=None, timeout=60):
    """-> (status, ctype, bytes). HTTPError answers are returned; anything else raises."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers.get("Content-Type") or "application/json", r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type") or "application/json", e.read()


def resident(base):
    _, _, raw = call(base, "/v1/models", timeout=15)
    return [m["id"] for m in json.loads(raw.decode("utf-8")).get("data", [])
            if isinstance(m, dict) and m.get("loaded")]


def grab(base, model, others):
    for o in others:
        try:
            call(base, "/v1/unload-model", {"model": o}, timeout=120)
        except Exception as e:  # noqa: BLE001
            print("unload %s failed: %s" % (o, type(e).__name__), file=sys.stderr)
    st, _, _ = call(base, "/v1/load-model", {"model": model}, timeout=LOAD_TIMEOUT_S)
    return st == 200


def is_timeout(e):
    import socket
    return isinstance(e, socket.timeout) or isinstance(getattr(e, "reason", None), socket.timeout)


def main(argv):
    base, src, out, timeout = argv[1].rstrip("/"), argv[2], argv[3], float(argv[4])
    with open(src, "rb") as f:
        raw_body = f.read()
    model = json.loads(raw_body.decode("utf-8")).get("model") or ""
    try:
        before = resident(base)
    except Exception as e:  # noqa: BLE001
        print("mlx-serve not answering: %s" % type(e).__name__, file=sys.stderr)
        return 3
    rc = 0
    status, ctype, body = 500, "application/json", b'{"error":"RenderPool: no clip was made"}'
    try:
        for attempt in range(MAX_OOM + 1):
            now = resident(base) if attempt else before
            if not grab(base, model, [m for m in now if m != model]):
                status, body = 503, json.dumps({"error": "RenderPool: mlx-serve would not load %s" % model}).encode()
                break
            req = urllib.request.Request(base + "/v1/video/generations", data=raw_body,
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    status, ctype, body = r.status, r.headers.get("Content-Type") or "application/json", r.read()
            except urllib.error.HTTPError as e:
                status, ctype, body = e.code, e.headers.get("Content-Type") or "application/json", e.read()
            if status == 503 and b"memory" in body.lower() and attempt < MAX_OOM:
                print("out of memory, evicting and retrying (%d/%d)" % (attempt + 1, MAX_OOM), file=sys.stderr)
                time.sleep(OOM_WAIT_S)
                continue
            break
    except Exception as e:  # noqa: BLE001
        rc = 4 if is_timeout(e) else 3
        print("clip failed: %s" % type(e).__name__, file=sys.stderr)
    finally:
        # put the engine back the way it was: our model out (unless it was already there), the others back in
        # each step on its own, so one failed reload no longer leaves every later model unloaded
        steps = ([("/v1/unload-model", model, 120)] if model not in before else []) + \
            [("/v1/load-model", m, LOAD_TIMEOUT_S) for m in before if m != model]
        for path, m, t in steps:
            try:
                call(base, path, {"model": m}, timeout=t)
            except Exception as e:  # noqa: BLE001
                print("restore failed: %s %s: %s" % (path.rsplit("/", 1)[-1], m, type(e).__name__), file=sys.stderr)
    if rc:
        return rc
    with open(out + ".body", "wb") as f:
        f.write(body)
    with open(out + ".meta", "w") as f:
        json.dump({"status": status, "ctype": ctype}, f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
