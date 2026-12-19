import unittest

from spillway.scenes import get_scene
from spillway.solver import FluidSolver


class TwoDyeTest(unittest.TestCase):
    def make(self, mode):
        sim = get_scene("calm", n=24).make_solver()
        sim.dye_advection = mode
        sim.conserve_dye = True
        sim.add_dye(6, 6, 3, 1.0, channel=1)
        return sim

    def test_both_channels_conserved_with_flux_transport(self):
        sim = self.make("flux")
        sim.conserve_dye = False
        m1, m2 = sim.dye_mass(), sim.dye2_mass()
        self.assertGreater(m2, 10)
        for _ in range(30):
            sim.step()
        self.assertLess(abs(sim.dye_mass() - m1) / m1, 1e-12)
        self.assertLess(abs(sim.dye2_mass() - m2) / m2, 1e-12)
        self.assertGreaterEqual(min(sim.dye2), 0.0)

    def test_second_channel_is_fixed_separately_in_semi_lagrangian_mode(self):
        sim = self.make("semi-lagrangian")
        m1, m2 = sim.dye_mass(), sim.dye2_mass()
        for _ in range(20):
            sim.step()
        self.assertAlmostEqual(sim.dye_mass(), m1, places=8)
        self.assertAlmostEqual(sim.dye2_mass(), m2, places=8)

    def test_channels_move_together_but_stay_separate(self):
        # the same blob in either channel ends up in the same place
        a = FluidSolver(24, 24, dt=0.1)
        b = FluidSolver(24, 24, dt=0.1)
        for sim in (a, b):
            sim.add_velocity(12, 12, 8, 3.0, 1.0)
            sim.project()
        a.add_dye(8, 10, 3, 1.0)
        b.add_dye(8, 10, 3, 1.0, channel=1)
        for _ in range(10):
            a.step()
            b.step()
        self.assertEqual(a.dye, b.dye2)
        self.assertEqual(sum(b.dye), 0.0)

    def test_second_dye_is_buoyant_and_channel_validated(self):
        sim = FluidSolver(16, 16, buoyancy=5.0)
        sim.add_dye(8, 8, 3, 1.0, channel=1)
        sim.step()
        self.assertGreater(max(sim.v), 0.1)
        with self.assertRaises(ValueError):
            sim.add_dye(8, 8, 2, 1.0, channel=2)

    def test_dye2_never_enters_obstacles(self):
        n = 20
        mask = [(i + 0.5 - 10) ** 2 + (j + 0.5 - 10) ** 2 <= 9 for j in range(n) for i in range(n)]
        sim = FluidSolver(n, n, solid=mask)
        sim.add_dye(10, 10, 6, 1.0, channel=1)
        for c, s in enumerate(mask):
            if s:
                self.assertEqual(sim.dye2[c], 0.0)


if __name__ == "__main__":
    unittest.main()
