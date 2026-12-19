import base64
import json
import os
import re
import shutil
import tempfile
import unittest

from spillway.run import main, simulate
from spillway.viewer import build_html, pack_frames, quantize_frames, unpack_frames


def extract_payload(html):
    m = re.search(r"const D = (\{.*?\});\n", html, re.S)
    return json.loads(m.group(1))


class ViewerTest(unittest.TestCase):
    def test_quantize_maps_to_bytes(self):
        data, scale = quantize_frames([[0.0, 0.5, 1.0, 2.0]], scale=1.0)
        self.assertEqual(list(data), [0, 128, 255, 255])
        self.assertEqual(scale, 1.0)

    def test_frame_packing_round_trips_and_compresses(self):
        n = 64
        data = bytes((k * 7 + (k // n) * 3) & 255 for k in range(n * 30))
        packed = pack_frames(data, n)
        self.assertEqual(unpack_frames(packed, n), data)
        still = bytes(range(n)) * 50          # 50 identical frames
        self.assertLess(len(pack_frames(still, n)), len(still) // 20)
        self.assertEqual(unpack_frames(pack_frames(b"", 0), 0), b"")

    def test_html_embeds_all_frames(self):
        meta, frames, solid, stats = simulate("obstacles", frames=6, n=16, seed=2)
        html = build_html(meta, frames, solid, stats)
        self.assertTrue(html.startswith("<!DOCTYPE html>"))
        d = extract_payload(html)
        self.assertEqual(d["count"], 6)
        self.assertEqual(d["encoding"], "zlib-delta")
        decoded = unpack_frames(base64.b64decode(d["frames"]), 16 * 16)
        self.assertEqual(decoded, quantize_frames(frames)[0])
        self.assertEqual(len(decoded), 6 * 16 * 16)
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

    def test_stats_export_csv_and_json(self):
        import csv
        tmp = tempfile.mkdtemp()
        try:
            c, j = os.path.join(tmp, "s.csv"), os.path.join(tmp, "d", "s.json")
            for path in (c, j):
                self.assertEqual(main(["--scene", "calm", "--frames", "5", "--size", "16", "--out",
                                       os.path.join(tmp, "p.html"), "--stats", path, "--quiet"]), 0)
            with open(c, newline="") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(rows[0], ["frame", "t", "mass", "ke", "div"])
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[5][0], "5")
            with open(j) as fh:
                d = json.load(fh)
            self.assertEqual(d["meta"]["scene"], "calm")
            self.assertEqual([r["frame"] for r in d["frames"]], [1, 2, 3, 4, 5])
            self.assertAlmostEqual(d["frames"][0]["mass"], float(rows[1][2]))
        finally:
            shutil.rmtree(tmp)

    def test_two_dye_player_embeds_both_channels(self):
        meta, frames, solid, stats = simulate("mixing", frames=4, n=16)
        self.assertEqual(len(meta["frames2"]), 4)
        d = extract_payload(build_html(meta, frames, solid, stats))
        self.assertIn("scale2", d)
        second = unpack_frames(base64.b64decode(d["frames2"]), 16 * 16)
        self.assertEqual(second, quantize_frames(meta["frames2"])[0])
        self.assertAlmostEqual(stats[0]["mass"], sum(frames[0]) + sum(meta["frames2"][0]), places=3)
        single = extract_payload(build_html(*simulate("calm", frames=2, n=16)))
        self.assertNotIn("frames2", single)

    def test_output_is_deterministic(self):
        a = build_html(*simulate("plume", frames=5, n=16, seed=3))
        b = build_html(*simulate("plume", frames=5, n=16, seed=3))
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
