import random
import unittest

from spillway.solver import BandedCholesky, FluidSolver


def disc_mask(n, cx, cy, r):
    return [(i + 0.5 - cx) ** 2 + (j + 0.5 - cy) ** 2 <= r * r
            for j in range(n) for i in range(n)]


def random_field(sim, seed=1, amp=3.0):
    rng = random.Random(seed)
    sim.u = [rng.uniform(-amp, amp) for _ in sim.u]
    sim.v = [rng.uniform(-amp, amp) for _ in sim.v]
    sim._zero_closed()


class BandedCholeskyTest(unittest.TestCase):
    def test_solves_tridiagonal_system(self):
        n = 12
        rows = []
        for i in range(n):
            row = {i: 4.0}
            if i > 0:
                row[i - 1] = -1.0
            rows.append(row)
        chol = BandedCholesky(n, 1, rows)
        x_true = [float(i % 5) - 2.0 for i in range(n)]
        rhs = [4 * x_true[i] - (x_true[i - 1] if i else 0) - (x_true[i + 1] if i < n - 1 else 0)
               for i in range(n)]
        x = chol.solve(rhs)
        for a, b in zip(x, x_true):
            self.assertAlmostEqual(a, b, places=10)

    def test_rejects_indefinite_matrix(self):
        with self.assertRaises(ValueError):
            BandedCholesky(2, 1, [{0: 1.0}, {0: 2.0, 1: 1.0}])


class ValidationTest(unittest.TestCase):
    def test_rejects_nonsense_parameters(self):
        for kw in ({"nx": 1}, {"ny": 0}, {"dt": 0.0}, {"dt": -0.1}, {"viscosity": -1.0},
                   {"diffusion": -0.5}, {"diffuse_iters": 0}):
            with self.assertRaises(ValueError, msg=str(kw)):
                FluidSolver(**dict({"nx": 8, "ny": 8}, **kw))
        with self.assertRaises(ValueError):
            FluidSolver(8, 8, solid=[False] * 10)


class ProjectionTest(unittest.TestCase):
    def test_divergence_below_tolerance_after_projection(self):
        sim = FluidSolver(32, 32)
        random_field(sim)
        self.assertGreater(sim.max_divergence(), 1.0)
        sim.project()
        self.assertLess(sim.max_divergence(), 1e-4)

    def test_divergence_free_with_obstacles(self):
        sim = FluidSolver(32, 32, solid=disc_mask(32, 14, 16, 5))
        random_field(sim, seed=7)
        sim.project()
        self.assertLess(sim.max_divergence(), 1e-4)

    def test_wall_splitting_the_box_still_projects(self):
        # a full-height wall leaves two sealed regions, each with its own
        # pressure null space; a single pin made the matrix singular
        for n, wall in ((8, 5), (16, 2), (32, 20)):
            mask = [i == wall for j in range(n) for i in range(n)]
            sim = FluidSolver(n, n, solid=mask)
            self.assertEqual(len(sim.pins), 2)
            random_field(sim, seed=n)
            sim.project()
            self.assertLess(sim.max_divergence(), 1e-10)
            self.assertLess(max(abs(p) for p in sim.pressure), 1e3)

    def test_sealed_pocket_inside_an_obstacle_ring(self):
        n = 24
        ring = [9 <= ((i + 0.5 - 12) ** 2 + (j + 0.5 - 12) ** 2) ** 0.5 <= 11
                for j in range(n) for i in range(n)]
        sim = FluidSolver(n, n, solid=ring)
        self.assertEqual(len(sim.pins), 2)
        random_field(sim, seed=11)
        sim.project()
        self.assertLess(sim.max_divergence(), 1e-10)

    def test_projection_is_idempotent(self):
        sim = FluidSolver(24, 24)
        random_field(sim, seed=3)
        sim.project()
        u1, v1 = list(sim.u), list(sim.v)
        sim.project()
        self.assertLess(max(abs(a - b) for a, b in zip(u1, sim.u)), 1e-9)
        self.assertLess(max(abs(a - b) for a, b in zip(v1, sim.v)), 1e-9)


class ObstacleTest(unittest.TestCase):
    def test_velocity_inside_and_on_obstacles_is_zero(self):
        n = 32
        mask = disc_mask(n, 16, 14, 5)
        sim = FluidSolver(n, n, dt=0.05, buoyancy=3.0, solid=mask)
        for _ in range(20):
            sim.add_dye(16, 4, 3, 0.5)
            sim.add_velocity(16, 4, 3, 0.0, 8.0)
            sim.step()
        # moving fluid somewhere ...
        self.assertGreater(max(abs(x) for x in sim.v), 1.0)
        # ... but nothing moves inside the obstacle
        for j in range(n):
            for i in range(n):
                if mask[j * n + i]:
                    uu, vv = sim.cell_velocity(i, j)
                    self.assertLess(abs(uu) + abs(vv), 1e-12)
                    self.assertEqual(sim.dye[j * n + i], 0.0)

    def test_outer_walls_have_no_normal_flow(self):
        n = 24
        sim = FluidSolver(n, n)
        random_field(sim, seed=5)
        sim.project()
        sim.advect_velocity()
        nu = n + 1
        for j in range(n):
            self.assertEqual(sim.u[j * nu], 0.0)
            self.assertEqual(sim.u[j * nu + n], 0.0)
        for i in range(n):
            self.assertEqual(sim.v[i], 0.0)
            self.assertEqual(sim.v[n * n + i], 0.0)


class DyeTest(unittest.TestCase):
    def test_mass_fixer_conserves_dye_with_obstacles(self):
        n = 32
        sim = FluidSolver(n, n, dt=0.05, diffusion=0.01, solid=disc_mask(n, 16, 12, 4))
        sim.add_dye(16, 22, 5, 1.0)
        sim.add_velocity(16, 22, 6, 4.0, -6.0)
        sim.project()
        m0 = sim.dye_mass()
        for _ in range(40):
            sim.step()
        self.assertLess(abs(sim.dye_mass() - m0) / m0, 1e-9)
        self.assertGreaterEqual(min(sim.dye), 0.0)

    def test_diffusion_conserves_mass_and_spreads(self):
        sim = FluidSolver(24, 24, diffusion=0.5, diffuse_iters=30)
        sim.add_dye(12, 12, 2, 1.0)
        m0, peak0 = sim.dye_mass(), max(sim.dye)
        for _ in range(5):
            sim.diffuse_dye()
        self.assertAlmostEqual(sim.dye_mass(), m0, places=6)
        self.assertLess(max(sim.dye), peak0)

    def test_dye_is_carried_by_flow(self):
        sim = FluidSolver(32, 32, dt=0.1)
        sim.add_dye(8, 16, 2, 1.0)
        for f in range(len(sim.u)):
            sim.u[f] = 10.0
        sim._zero_closed()  # walls stay closed; interior faces carry the flow
        centre = lambda: sum((c % 32) * d for c, d in enumerate(sim.dye)) / sim.dye_mass()
        x0 = centre()
        for _ in range(5):
            sim.advect_dye()
        self.assertGreater(centre(), x0 + 1.0)


if __name__ == "__main__":
    unittest.main()
