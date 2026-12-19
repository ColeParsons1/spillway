import json
import os
import tempfile
import unittest

from spillway.scenes import get_scene
from spillway.solver import FluidSolver


class StateTest(unittest.TestCase):
    def test_saved_state_continues_bit_for_bit(self):
        scene = get_scene("obstacles", n=20, seed=3)
        sim = scene.make_solver()
        for frame in range(8):
            scene.sources(sim, frame)
            sim.step()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.json")
            sim.save_state(path)
            copy = FluidSolver.load_state(path)
        self.assertEqual(copy.solid, sim.solid)
        self.assertEqual((copy.time, copy.steps), (sim.time, sim.steps))
        for frame in range(8, 14):
            scene.sources(sim, frame)
            sim.step()
        rescene = get_scene("obstacles", n=20, seed=3)
        for frame in range(8):
            rescene.rng.uniform(-0.4, 0.4)          # replay the jitter draws already used
        for frame in range(8, 14):
            rescene.sources(copy, frame)
            copy.step()
        self.assertEqual(copy.u, sim.u)
        self.assertEqual(copy.dye, sim.dye)

    def test_two_dye_state_and_parameters_round_trip(self):
        scene = get_scene("mixing", n=16)
        sim = scene.make_solver()
        sim.vorticity = 0.4
        sim.step()
        d = json.loads(json.dumps(sim.state()))
        copy = FluidSolver.from_state(d)
        self.assertEqual(copy.dye2, sim.dye2)
        self.assertEqual((copy.vorticity, copy.dye_advection), (0.4, "flux"))
        copy.step()
        sim.step()
        self.assertEqual(copy.dye2, sim.dye2)

    def test_runner_saves_final_state(self):
        from spillway.run import main
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "end.json")
            self.assertEqual(main(["--scene", "calm", "--frames", "3", "--size", "16", "--quiet",
                                   "--out", os.path.join(d, "p.html"), "--save-state", path]), 0)
            sim = FluidSolver.load_state(path)
        self.assertEqual(sim.steps, 3)
        self.assertAlmostEqual(sim.time, 0.15)
        self.assertLess(sim.max_divergence(), 1e-10)

    def test_rejects_foreign_or_mismatched_state(self):
        with self.assertRaises(ValueError):
            FluidSolver.from_state({"format": "other"})
        d = FluidSolver(8, 8).state()
        d["u"] = d["u"][:-1]
        with self.assertRaises(ValueError):
            FluidSolver.from_state(d)


if __name__ == "__main__":
    unittest.main()
