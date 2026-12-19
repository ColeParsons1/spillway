import contextlib
import io
import unittest

from spillway.study import convergence, main


class StudyTest(unittest.TestCase):
    def test_rows_per_size_with_round_off_divergence(self):
        rows = convergence("plume", sizes=(12, 16), sim_time=0.5, advection="flux")
        self.assertEqual([r["n"] for r in rows], [12, 16])
        for r in rows:
            self.assertEqual(r["steps"], 10)
            self.assertLess(r["max_div"], 1e-10)
            self.assertLess(abs(r["drift"]), 1e-12)
            self.assertTrue(0.0 < r["rise"] < 1.0)

    def test_semi_lagrangian_drift_is_reported(self):
        rows = convergence("calm", sizes=(16,), sim_time=1.5, advection="semi-lagrangian")
        self.assertGreater(abs(rows[0]["drift"]), 1e-3)

    def test_defaults_to_flux_and_accepts_vorticity(self):
        rows = convergence("calm", sizes=(16,), sim_time=0.5, vorticity=0.5)
        self.assertLess(abs(rows[0]["drift"]), 1e-12)
        self.assertLess(rows[0]["max_div"], 1e-10)

    def test_validation_and_cli(self):
        for kw in ({"sim_time": 0.0}, {"sizes": (4,)}, {"advection": "x"}, {"vorticity": -1.0}):
            with self.assertRaises(ValueError):
                convergence("plume", **dict({"sizes": (12,), "sim_time": 0.1}, **kw))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(main(["--scene", "calm", "--sizes", "12", "--time", "0.2"]), 0)
        self.assertIn("mass drift", buf.getvalue())
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            main(["--sizes", "a,b"])
        self.assertIn("--sizes", err.getvalue())


if __name__ == "__main__":
    unittest.main()
