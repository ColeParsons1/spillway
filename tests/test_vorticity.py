import math
import unittest

from spillway.run import simulate
from spillway.scenes import get_scene
from spillway.solver import FluidSolver


class VorticityTest(unittest.TestCase):
    def test_curl_of_solid_body_rotation(self):
        n = 24
        sim = FluidSolver(n, n)
        om = 0.5
        nu = n + 1
        c0 = n / 2.0
        for j in range(n):
            for i in range(nu):
                sim.u[j * nu + i] = -om * (j + 0.5 - c0)
        for j in range(n + 1):
            for i in range(n):
                sim.v[j * n + i] = om * (i + 0.5 - c0)
        w = sim.curl()
        mid = (n // 2) * n + n // 2
        self.assertAlmostEqual(w[mid], 2 * om, places=9)

    def run_calm(self, eps, steps=40):
        sim = get_scene("calm", n=32).make_solver()
        sim.vorticity = eps
        for _ in range(steps):
            sim.step()
            self.assertLess(sim.max_divergence(), 1e-10)
        return sim

    def test_confinement_keeps_eddies_alive_and_divergence_at_round_off(self):
        off, on = self.run_calm(0.0), self.run_calm(0.5)
        ens = lambda s: sum(x * x for x in s.curl())
        self.assertGreater(ens(on), 1.2 * ens(off))
        self.assertGreater(on.kinetic_energy(), off.kinetic_energy())

    def test_zero_strength_changes_nothing_and_obstacles_stay_still(self):
        a = get_scene("obstacles", n=24).make_solver()
        b = get_scene("obstacles", n=24).make_solver()
        b.vorticity = 0.8
        sc = get_scene("obstacles", n=24)
        for f in range(10):
            sc.sources(a, f)
            a.step()
        sc2 = get_scene("obstacles", n=24)
        for f in range(10):
            sc2.sources(b, f)
            b.step()
        ref = get_scene("obstacles", n=24)
        c = ref.make_solver()
        for f in range(10):
            ref.sources(c, f)
            c.step()
        self.assertEqual(a.u, c.u)
        self.assertNotEqual(a.u, b.u)
        for k, s in enumerate(b.solid):
            if s:
                uu, vv = b.cell_velocity(k % 24, k // 24)
                self.assertEqual(abs(uu) + abs(vv), 0.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            FluidSolver(8, 8, vorticity=-1.0)
        with self.assertRaises(ValueError):
            simulate("plume", frames=1, n=16, vorticity=-0.5)
        meta, frames, _, stats = simulate("plume", frames=3, n=16, vorticity=0.5)
        self.assertEqual(len(frames), 3)
        self.assertTrue(math.isfinite(stats[-1]["ke"]))


if __name__ == "__main__":
    unittest.main()
