import math
import unittest

from spillway.solver import FluidSolver


def centroid_y(field, nx):
    m = sum(field)
    return sum((c // nx + 0.5) * q for c, q in enumerate(field)) / m


class HeatTest(unittest.TestCase):
    def test_heat_lifts_passive_smoke(self):
        sim = FluidSolver(24, 24, heat_buoyancy=10.0)
        sim.add_heat(12, 5, 3, 1.0)
        sim.add_dye(12, 5, 3, 1.0)           # dye itself is not buoyant here
        y0 = centroid_y(sim.dye, 24)
        for _ in range(30):
            sim.step()
            self.assertLess(sim.max_divergence(), 1e-10)
        self.assertGreater(centroid_y(sim.dye, 24), y0 + 2.0)

    def test_cooling_is_newtonian_and_transport_conserves_heat(self):
        sim = FluidSolver(16, 16, dt=0.1, cooling=0.5)
        sim.add_heat(8, 8, 3, 2.0)
        sim.add_velocity(8, 8, 4, 2.0, 1.0)
        sim.project()
        h0 = sim.heat_content()
        for _ in range(10):
            sim.step()
        self.assertAlmostEqual(sim.heat_content() / h0, math.exp(-0.5 * 1.0), places=10)
        cold = FluidSolver(16, 16, dt=0.1)
        cold.add_heat(8, 8, 3, 2.0)
        for _ in range(10):
            cold.step()
        self.assertAlmostEqual(cold.heat_content(), h0, places=10)

    def test_cooled_smoke_stops_rising(self):
        def rise(cooling):
            sim = FluidSolver(24, 24, heat_buoyancy=10.0, cooling=cooling)
            sim.add_heat(12, 5, 3, 1.0)
            sim.add_dye(12, 5, 3, 1.0)
            for _ in range(30):
                sim.step()
            return centroid_y(sim.dye, 24)
        self.assertGreater(rise(0.0), rise(3.0) + 1.0)

    def test_unused_heat_changes_nothing_and_state_round_trips(self):
        a = FluidSolver(16, 16, buoyancy=2.0)
        b = FluidSolver(16, 16, buoyancy=2.0, heat_buoyancy=5.0, cooling=1.0)
        for sim in (a, b):
            sim.add_dye(8, 4, 2, 1.0)
            for _ in range(5):
                sim.step()
        self.assertEqual(a.v, b.v)
        b.add_heat(8, 4, 2, 1.0)
        b.step()
        c = FluidSolver.from_state(b.state())
        self.assertEqual((c.heat_buoyancy, c.cooling, c.temperature), (5.0, 1.0, b.temperature))
        with self.assertRaises(ValueError):
            FluidSolver(8, 8, cooling=-1.0)


if __name__ == "__main__":
    unittest.main()
