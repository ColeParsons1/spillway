import random
import unittest

from spillway.solver import BandedCholesky, FluidSolver


def dense_solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for k in range(n):
        p = max(range(k, n), key=lambda r: abs(M[r][k]))
        M[k], M[p] = M[p], M[k]
        for r in range(k + 1, n):
            f = M[r][k] / M[k][k]
            for c in range(k, n + 1):
                M[r][c] -= f * M[k][c]
    x = [0.0] * n
    for k in range(n - 1, -1, -1):
        x[k] = (M[k][n] - sum(M[k][c] * x[c] for c in range(k + 1, n))) / M[k][k]
    return x


class CholeskyAgainstDenseTest(unittest.TestCase):
    def test_random_spd_band_matrices(self):
        rng = random.Random(4)
        for n, band in ((12, 1), (20, 3), (30, 6)):
            # A = B B^T + n I with B lower-banded -> SPD with bandwidth `band`
            B = [[rng.uniform(-1, 1) if 0 <= i - j <= band // 2 else 0.0 for j in range(n)]
                 for i in range(n)]
            A = [[sum(B[i][k] * B[j][k] for k in range(n)) + (n if i == j else 0.0)
                  for j in range(n)] for i in range(n)]
            rows = [dict((j, A[i][j]) for j in range(max(0, i - band), i + 1) if A[i][j] != 0.0)
                    for i in range(n)]
            rhs = [rng.uniform(-5, 5) for _ in range(n)]
            x = BandedCholesky(n, band, rows).solve(rhs)
            for a, b in zip(x, dense_solve(A, rhs)):
                self.assertAlmostEqual(a, b, places=10)


class SolverBehaviourTest(unittest.TestCase):
    def swirl(self, **kw):
        sim = FluidSolver(24, 24, dt=0.05, **kw)
        sim.add_velocity(12, 12, 6, 5.0, 2.0)
        sim.project()
        return sim

    def test_viscosity_drains_kinetic_energy(self):
        inviscid, viscous = self.swirl(), self.swirl(viscosity=2.0)
        e0 = inviscid.kinetic_energy()
        for _ in range(15):
            inviscid.step()
            viscous.step()
        self.assertLess(viscous.kinetic_energy(), 0.8 * inviscid.kinetic_energy())
        self.assertLessEqual(inviscid.kinetic_energy(), e0 * 1.0001)

    def test_set_solid_clears_dye_and_keeps_projection_exact(self):
        sim = self.swirl()
        sim.add_dye(12, 12, 6, 1.0)
        mask = [(i + 0.5 - 12) ** 2 + (j + 0.5 - 12) ** 2 <= 9 for j in range(24) for i in range(24)]
        sim.set_solid(mask)
        for c, s in enumerate(mask):
            if s:
                self.assertEqual(sim.dye[c], 0.0)
        sim.project()
        self.assertLess(sim.max_divergence(), 1e-10)
        for _ in range(5):
            sim.step()
        self.assertLess(sim.max_divergence(), 1e-10)

    def test_cell_velocity_averages_faces(self):
        sim = FluidSolver(4, 4)
        nu = 5
        sim.u[1 * nu + 1], sim.u[1 * nu + 2] = 2.0, 4.0
        sim.v[1 * 4 + 1], sim.v[2 * 4 + 1] = -1.0, 3.0
        self.assertEqual(sim.cell_velocity(1, 1), (3.0, 1.0))

    def test_add_dye_respects_disc_and_obstacles(self):
        mask = [False] * 64
        mask[3 * 8 + 3] = True
        sim = FluidSolver(8, 8, solid=mask)
        sim.add_dye(4, 4, 1.0, 2.0)
        lit = sorted(c for c, d in enumerate(sim.dye) if d)
        self.assertEqual(lit, [3 * 8 + 4, 4 * 8 + 3, 4 * 8 + 4])
        self.assertEqual(sim.dye_mass(), 6.0)


if __name__ == "__main__":
    unittest.main()
