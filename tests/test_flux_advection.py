import unittest

from spillway.scenes import get_scene
from spillway.solver import FluidSolver


def disc_mask(n, cx, cy, r):
    return [(i + 0.5 - cx) ** 2 + (j + 0.5 - cy) ** 2 <= r * r
            for j in range(n) for i in range(n)]


class FluxAdvectionTest(unittest.TestCase):
    def test_conserves_mass_to_round_off_without_the_fixer(self):
        scene = get_scene("calm", n=32)
        sim = scene.make_solver()
        sim.conserve_dye = False
        sim.dye_advection = "flux"
        m0 = sim.dye_mass()
        for _ in range(60):
            sim.step()
        self.assertLess(abs(sim.dye_mass() - m0) / m0, 1e-12)

    def test_conserves_mass_around_obstacles(self):
        n = 32
        sim = FluidSolver(n, n, dt=0.05, solid=disc_mask(n, 16, 12, 4), conserve_dye=False,
                          dye_advection="flux")
        sim.add_dye(16, 22, 5, 1.0)
        sim.add_velocity(16, 22, 6, 4.0, -6.0)
        sim.project()
        m0 = sim.dye_mass()
        for _ in range(40):
            sim.step()
            for c, s in enumerate(sim.solid):
                if s:
                    self.assertEqual(sim.dye[c], 0.0)
        self.assertLess(abs(sim.dye_mass() - m0) / m0, 1e-12)

    def test_no_negative_dye_and_no_new_maxima(self):
        scene = get_scene("calm", n=32)
        sim = scene.make_solver()
        sim.dye_advection = "flux"
        peak0 = max(sim.dye)
        for _ in range(40):
            sim.step()
            self.assertGreaterEqual(min(sim.dye), 0.0)
            self.assertLessEqual(max(sim.dye), peak0 + 1e-12)

    def test_dye_is_carried_by_flow_and_substeps_follow_speed(self):
        sim = FluidSolver(32, 32, dt=0.1, dye_advection="flux")
        sim.add_dye(8, 16, 2, 1.0)
        for f in range(len(sim.u)):
            sim.u[f] = 10.0
        sim._zero_closed()
        centre = lambda: sum((c % 32) * d for c, d in enumerate(sim.dye)) / sim.dye_mass()
        x0 = centre()
        for _ in range(5):
            sim.advect_dye()
        self.assertGreater(centre(), x0 + 3.0)
        # 10 cells/s * 0.1 s = Courant 1 -> two sub-steps at the 0.5 limit
        self.assertEqual(sim.last_dye_substeps, 2)

    def test_rejects_unknown_scheme(self):
        with self.assertRaises(ValueError):
            FluidSolver(8, 8, dye_advection="spectral")


if __name__ == "__main__":
    unittest.main()
