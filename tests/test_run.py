import base64
import json
import os
import re
import shutil
import tempfile
import unittest

from spillway.run import main, simulate
from spillway.viewer import build_html, quantize_frames


def extract_payload(html):
    m = re.search(r"const D = (\{.*?\});\n", html, re.S)
    return json.loads(m.group(1))


class ViewerTest(unittest.TestCase):
    def test_quantize_maps_to_bytes(self):
        data, scale = quantize_frames([[0.0, 0.5, 1.0, 2.0]], scale=1.0)
        self.assertEqual(list(data), [0, 128, 255, 255])
        self.assertEqual(scale, 1.0)

    def test_html_embeds_all_frames(self):
        meta, frames, solid, stats = simulate("obstacles", frames=6, n=16, seed=2)
        html = build_html(meta, frames, solid, stats)
        self.assertTrue(html.startswith("<!DOCTYPE html>"))
        d = extract_payload(html)
        self.assertEqual(d["count"], 6)
        self.assertEqual(len(base64.b64decode(d["frames"])), 6 * 16 * 16)
        self.assertEqual(sum(base64.b64decode(d["solid"])), sum(solid))
        self.assertEqual(len(d["stats"]), 6)
        self.assertLess(max(s["div"] for s in d["stats"]), 1e-4)

    def test_cli_writes_player(self):
        tmp = tempfile.mkdtemp()
        try:
            out = os.path.join(tmp, "sub", "p.html")
            rc = main(["--scene", "plume", "--frames", "4", "--size", "16", "--out", out, "--quiet"])
            self.assertEqual(rc, 0)
            with open(out, encoding="utf-8") as fh:
                d = extract_payload(fh.read())
            self.assertEqual(d["scene"], "plume")
            self.assertEqual(d["nx"], 16)
        finally:
            shutil.rmtree(tmp)

    def test_cli_rejects_bad_arguments(self):
        import contextlib, io
        for argv, msg in ((["--frames", "0"], "--frames"), (["--size", "4"], "--size"),
                          (["--size", "999"], "--size"), (["--substeps", "0"], "--substeps")):
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                main(argv + ["--out", os.devnull, "--quiet"])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn(msg, err.getvalue())
        with self.assertRaises(ValueError):
            simulate("plume", frames=0, n=16)

    def test_advection_override(self):
        _, frames, _, stats = simulate("calm", frames=10, n=16, advection="flux")
        m0 = sum(frames[0])
        self.assertTrue(all(abs(s["mass"] - stats[0]["mass"]) < 1e-3 for s in stats))
        self.assertGreater(m0, 0)
        with self.assertRaises(ValueError):
            simulate("calm", frames=2, n=16, advection="magic")

    def test_output_is_deterministic(self):
        a = build_html(*simulate("plume", frames=5, n=16, seed=3))
        b = build_html(*simulate("plume", frames=5, n=16, seed=3))
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
