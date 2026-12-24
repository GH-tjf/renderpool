#!/usr/bin/env python3
"""A box in no pool is OFF (reason, who date) or RETIRED (reason), never DOWN; DOWN is kept for a box that is
in a pool and failing its probe; the reason survives a restart. Fake engines only (see test_renderpool.py)."""
import contextlib
import io
import json
import os
import sys
import time
import unittest
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import renderpool  # noqa: E402
from test_renderpool import Base  # noqa: E402


class TestBoxHealth(Base):
    def mk(self, name, f, abilities=("image",), pools=None):
        return {"name": name, "where": "local", "local_port": f.port, "app": "other", "abilities": list(abilities),
                "pools": pools if pools is not None else dict((k, k in abilities) for k in ("image", "video"))}

    def boxes_api(self):
        with urllib.request.urlopen(self.base + "/renderpool/api/boxes", timeout=5) as r:
            return dict((b["name"], b) for b in json.loads(r.read())["boxes"])

    def ctl_status(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            renderpool.ctl_main(["--url", self.base, "status"])
        return dict((ln.split()[1], ln) for ln in out.getvalue().splitlines() if ln.strip().startswith("box "))

    def test_status_shows_off_and_retired_not_down_and_down_only_for_in_pool(self):
        fa, fb, fc, fd = self.fake(), self.fake(), self.fake(), self.fake()
        self.broker([self.mk("a", fa), self.mk("b", fb), self.mk("c", fc), self.mk("dead", fd)])
        fd.stop()                                             # in a pool and failing its probe: DOWN
        self.wait_until(lambda: self.boxes_api()["dead"]["status"] == "DOWN", what="dead DOWN")
        self.assertEqual(self.ctl("pool", box="b", kind="image", on=False, reason="runs the chat engine", by="alex")[0], 200)
        self.assertEqual(self.ctl("retire", box="c", reason="returned to the maker")[0], 200)
        lines = self.ctl_status()
        day = time.strftime("%Y-%m-%d")
        self.assertIn("OFF (runs the chat engine, alex %s)" % day, lines["b"])
        self.assertNotIn("DOWN", lines["b"])
        self.assertIn("RETIRED (returned to the maker)", lines["c"])
        self.assertNotIn("DOWN", lines["c"])
        self.assertIn(" DOWN ", lines["dead"])
        self.assertIn(" up ", lines["a"])
        api = self.boxes_api()
        self.assertEqual([api[n]["status"] for n in ("a", "b", "c", "dead")], ["up", "OFF", "RETIRED", "DOWN"])
        self.assertIsNotNone(api["dead"]["down_since"])
        self.assertIsNone(api["a"]["down_since"])
        self.assertEqual(api["b"]["off"]["reason"], "runs the chat engine")
        self.assertEqual(api["c"]["retired"]["reason"], "returned to the maker")
        st = dict((x["name"], x) for x in self.state()["boxes"])          # the page's view
        self.assertTrue(st["b"]["status_label"].startswith("OFF (runs the chat engine"))
        with open(os.path.join(self.tmp, "state", "pool-changes.log")) as f:
            log = f.read()
        self.assertIn("runs the chat engine", log)
        self.assertIn("RETIRED: returned to the maker", log)

    def test_unchecked_with_no_reason_is_off_not_down(self):
        fa, fb = self.fake(), self.fake()
        self.broker([self.mk("a", fa), self.mk("b", fb, pools={"image": False, "video": False})])
        fb.stop()
        lines = self.ctl_status()
        self.assertIn("OFF (no reason recorded)", lines["b"])
        self.assertNotIn("DOWN", lines["b"])

    def test_retired_box_stays_out_of_every_pool_until_unretired(self):
        fa, fb = self.fake(), self.fake()
        self.broker([self.mk("a", fa), self.mk("b", fb, ("image", "video"))])
        self.assertEqual(self.ctl("retire", box="b")[0], 400)                            # a reason is required
        self.assertEqual(self.ctl("retire", box="b", reason="gone")[0], 200)
        api = self.boxes_api()
        self.assertEqual(api["b"]["pools"], {"image": False, "video": False})
        self.assertEqual(self.ctl("pool", box="b", kind="image", on=True)[0], 409)
        rec = dict((k, v) for k, v in api["b"].items() if k in renderpool.boxlib.FIELDS)
        rec["pools"] = {"image": True, "video": False}
        self.assertEqual(self.ctl("box-edit", **rec)[0], 400)                           # nor through the page form
        self.assertNotIn("b", self.liveness()["boxes_up"])
        self.assertEqual(self.ctl("unretire", box="b")[0], 200)
        self.assertEqual(self.boxes_api()["b"]["status"], "OFF")
        self.assertEqual(self.ctl("pool", box="b", kind="image", on=True)[0], 200)
        self.wait_until(lambda: self.boxes_api()["b"]["status"] == "up", what="b up again")
        self.assertIsNone(self.boxes_api()["b"]["off"])                                # in a pool: no OFF record

    def test_reason_survives_restart(self):
        fa, fb, fc = self.fake(), self.fake(), self.fake()
        b = self.broker([self.mk("a", fa), self.mk("b", fb), self.mk("c", fc)])
        self.assertEqual(self.ctl("pool", box="b", kind="image", on=False, reason="kept for chat", by="alex")[0], 200)
        self.assertEqual(self.ctl("retire", box="c", reason="sold")[0], 200)
        b.stop()
        self.brokers.remove(b)
        cfg = dict(b.cfg)
        cfg["port"] = 0
        b2 = renderpool.Broker(cfg, box_cmd=self.sh, spawn=self.spawn).start()
        self.brokers.append(b2)
        self.base = "http://127.0.0.1:%d" % b2.port
        api = self.boxes_api()
        self.assertTrue(api["b"]["status_label"].startswith("OFF (kept for chat, alex "), api["b"]["status_label"])
        self.assertEqual(api["c"]["status_label"], "RETIRED (sold)")

    def test_last_jobs_lists_failures_newest_first(self):
        fa = self.fake()
        self.broker([self.mk("a", fa)])
        fa.fail = (500, b'{"error":"boom"}')
        for i in range(3):
            self.post("f%d" % i)
        self.assertEqual(self.boxes_api()["a"]["last_jobs"], ["failed", "failed", "failed"])

    def liveness(self):
        with urllib.request.urlopen(self.base + "/", timeout=5) as r:
            return json.loads(r.read())


if __name__ == "__main__":
    unittest.main()
