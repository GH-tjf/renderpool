"""RenderPool engine plug-ins.

Every engine answers three questions for one box, and nothing else in RenderPool talks to an engine:

    class Engine:
        def __init__(self, base_url, box, run_cmd=None, dt_models_dir=None): ...
        def is_up(self, timeout) -> bool
        def list_models(self) -> set | None          # None = unknown; RenderPool then never uses the box
        def run(self, endpoint, body, timeout) -> (status, content_type, body_bytes)
            # raises EngineDown(reason) when nothing answers, EngineTimeout when the run timed out
        def interrupt(self) -> bool | None             # OPTIONAL: stop the job the box is drawing now, so
            # its run() returns early; True = stopped one, False = nothing running, None = this box cannot stop a running job

base_url is http://127.0.0.1:<local_port> (a remote box is reached through its ssh tunnel). box is the
validated box record. run_cmd(which, argv, timeout) -> (rc, stdout) runs an argv built by
boxes.commands(); an engine never builds its own shell command. Commands are run, never logged.

To add an engine: write engines/<name>.py with one class, add it to ENGINES below, and make
test_engine_contract.run_contract pass against a fake server for it.
"""


class EngineDown(Exception):
    """Nothing answered (refused, reset, unreachable). The job goes back to the queue."""


class BoxSaysDown(EngineDown):
    """The box answered, but said it cannot draw right now (e.g. its app stalled). The job goes back to
    the queue and the box sits out one down_retry_s, so the job goes to another box first: a quick health
    probe can pass while the app is still wedged."""


class EngineTimeout(Exception):
    """The engine took longer than the run timeout. The caller gets 504."""


from engines.a1111 import A1111Engine  # noqa: E402
from engines.mlxserve import MlxServeEngine  # noqa: E402
from engines.comfyui import ComfyUIEngine  # noqa: E402

ENGINES = {"a1111": A1111Engine, "mlxserve": MlxServeEngine, "comfyui": ComfyUIEngine}


def endpoints_of(engine, kind=None):
    """-> the job endpoints an engine runs (an engine without ENDPOINTS runs the A1111 pair). With kind, only those it
    runs for that kind of model: KIND_ENDPOINTS {kind: endpoints} narrows it (comfyui draws a clip only on video; Draw
    Things, which has none, makes clips through txt2img/img2img)."""
    eps = tuple(getattr(engine, "ENDPOINTS", ("txt2img", "img2img")))
    ke = getattr(engine, "KIND_ENDPOINTS", None)
    if kind and ke:
        eps = tuple(e for e in eps if e in ke.get(kind, ()))
    return eps


def needs_of(endpoint, body):
    """-> the request features a job uses that not every engine honors. RenderPool gives the job only to a box
    whose engine lists them all in FEATURES, so a field is never silently dropped by an engine that ignores it
    (mlx-serve was seen answering two references with a byte-for-byte copy of the input).
      multi_ref   more than one ref_images / ref_audios on /v1/video/generations
      first_last  first_frame or last_frame
      continue    continue_from (the previous clip's answer)"""
    if not isinstance(body, dict):
        return frozenset()
    n = set()
    if endpoint == "video" and (len(body.get("ref_images") or []) > 1 or len(body.get("ref_audios") or []) > 1):
        n.add("multi_ref")
    if body.get("first_frame") or body.get("last_frame"):
        n.add("first_last")
    if body.get("continue_from") is not None:
        n.add("continue")
    return frozenset(n)


def features_of(engine, endpoint):
    """-> the needs_of features an engine honors on this endpoint: FEATURES is {endpoint: features}; none unless
    it says so (an engine may honor a field on one endpoint only, e.g. comfyui continues clips, not pictures)."""
    return frozenset((getattr(engine, "FEATURES", None) or {}).get(endpoint, ()))
