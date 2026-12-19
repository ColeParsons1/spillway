import unittest

from spillway.scenes import SCENES, get_scene, parse_obstacle_map


class SceneTest(unittest.TestCase):
    def test_divergence_stays_small_during_plume(self):
        scene = get_scene("plume", n=32)
        sim = scene.make_solver()
        for frame in range(25):
            scene.sources(sim, frame)
            sim.step()
            self.assertLess(sim.max_divergence(), 1e-4)

    def test_dye_mass_roughly_conserved_without_sources(self):
        # Raw semi-Lagrangian advection (mass fixer off): only roughly conserved.
        scene = get_scene("calm", n=32)
        sim = scene.make_solver()
        sim.conserve_dye = False
        sim.dye_advection = "semi-lagrangian"
        m0 = sim.dye_mass()
        self.assertGreater(m0, 10)
        for _ in range(30):
            sim.step()
        drift = abs(sim.dye_mass() - m0) / m0
        self.assertLess(drift, 0.15, "dye mass drifted by %.2f%%" % (100 * drift))

    def test_default_transport_conserves_mass_without_the_fixer(self):
        # the default flux-form scheme needs no global correction at all
        for name in ("calm", "obstacles"):
            scene = get_scene(name, n=32)
            sim = scene.make_solver()
            self.assertEqual(sim.dye_advection, "flux")
            sim.conserve_dye = False
            sim.dye_decay = 0.0
            injected = sim.dye_mass()
            for frame in range(30):
                before = sim.dye_mass()
                scene.sources(sim, frame)
                injected += sim.dye_mass() - before
                sim.step()
            self.assertLess(abs(sim.dye_mass() - injected) / injected, 1e-12, name)

    def test_obstacle_scene_keeps_solids_still(self):
        scene = get_scene("obstacles", n=32)
        sim = scene.make_solver()
        self.assertTrue(any(sim.solid))
        for frame in range(20):
            scene.sources(sim, frame)
            sim.step()
        n = sim.nx
        worst = 0.0
        for c, s in enumerate(sim.solid):
            if s:
                uu, vv = sim.cell_velocity(c % n, c // n)
                worst = max(worst, abs(uu) + abs(vv))
        self.assertLess(worst, 1e-12)

    def test_drops_sink(self):
        scene = get_scene("drops", n=32, seed=1)
        sim = scene.make_solver()
        def centroid_y():
            m = sim.dye_mass()
            return sum((c // sim.nx + 0.5) * d for c, d in enumerate(sim.dye)) / m
        scene.sources(sim, 0)
        y0 = centroid_y()
        for frame in range(1, 30):
            scene.sources(sim, frame)
            sim.step()
        self.assertLess(centroid_y(), y0 - 1.0)

    def test_all_scenes_registered(self):
        self.assertEqual(sorted(SCENES), ["calm", "drops", "mixing", "obstacles", "plume", "smoke"])

    def test_mixing_scene_winds_two_conserved_dyes_together(self):
        import math
        scene = get_scene("mixing", n=24)
        sim = scene.make_solver()
        m1, m2 = sim.dye_mass(), sim.dye2_mass()
        overlap = lambda: (sum(a * b for a, b in zip(sim.dye, sim.dye2))
                           / math.sqrt(sum(a * a for a in sim.dye) * sum(b * b for b in sim.dye2)))
        self.assertEqual(overlap(), 0.0)
        for frame in range(60):
            scene.sources(sim, frame)
            sim.step()
            self.assertLess(sim.max_divergence(), 1e-10)
        self.assertGreater(overlap(), 0.2)
        self.assertLess(abs(sim.dye_mass() - m1) / m1, 1e-12)
        self.assertLess(abs(sim.dye2_mass() - m2) / m2, 1e-12)


class CoolingSmokeTest(unittest.TestCase):
    def test_heat_settles_while_smoke_accumulates(self):
        scene = get_scene("smoke", n=20)
        sim = scene.make_solver()
        heat, smoke = {}, {}
        for frame in range(120):
            scene.sources(sim, frame)
            sim.step()
            self.assertLess(sim.max_divergence(), 1e-10)
            if frame + 1 in (80, 120):
                heat[frame + 1], smoke[frame + 1] = sim.heat_content(), sim.dye_mass()
        # cooling balances the injected heat ...
        self.assertAlmostEqual(heat[120] / heat[80], 1.0, delta=0.02)
        # ... while the passive smoke keeps piling up
        self.assertGreater(smoke[120], 1.4 * smoke[80])
        # heat, not the smoke, does the lifting
        self.assertEqual(sim.buoyancy, 0.0)
        self.assertGreater(max(sim.v), 0.5)


class ObstacleMapTest(unittest.TestCase):
    def test_top_line_is_the_top_of_the_box_and_art_is_stretched(self):
        mask = parse_obstacle_map("#...\n....\n....\n...#\n", 8)
        at = lambda i, j: mask[j * 8 + i]
        self.assertTrue(at(0, 7) and at(1, 6))          # top-left block
        self.assertTrue(at(7, 0) and at(6, 1))          # bottom-right block
        self.assertFalse(at(0, 0) or at(7, 7))
        self.assertEqual(sum(mask), 8)

    def test_ragged_lines_blank_edges_and_markers(self):
        mask = parse_obstacle_map("\n\nX@\n#\n\n", 4)
        self.assertEqual(sum(mask), 8 + 4)              # whole top half, left quarter of the bottom
        for bad in ("", "   \n", "##\n##"):
            with self.assertRaises(ValueError):
                parse_obstacle_map(bad, 4)

    def test_runner_adds_map_and_keeps_physics(self):
        import os
        from spillway.run import main, simulate
        art = "........\n........\n..####..\n........\n........\n........\n"
        meta, frames, solid, stats = simulate("plume", frames=8, n=16, obstacle_map=art)
        self.assertEqual(sum(solid), sum(parse_obstacle_map(art, 16)))
        self.assertLess(max(s["div"] for s in stats), 1e-10)
        for c, sd in enumerate(solid):
            if sd:
                self.assertEqual(frames[-1][c], 0.0)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        rc = main(["--scene", "calm", "--frames", "2", "--size", "16", "--quiet", "--out", os.devnull,
                   "--obstacles", os.path.join(here, "examples", "funnel.txt")])
        self.assertEqual(rc, 0)


class SceneDeterminismTest(unittest.TestCase):
    def run_scene(self, name, seed):
        scene = get_scene(name, n=24, seed=seed)
        sim = scene.make_solver()
        for frame in range(15):
            scene.sources(sim, frame)
            sim.step()
        return sim.dye, sim.u, sim.v

    def test_same_seed_same_result(self):
        for name in ("plume", "obstacles", "drops"):
            self.assertEqual(self.run_scene(name, 4), self.run_scene(name, 4))

    def test_different_seed_differs(self):
        self.assertNotEqual(self.run_scene("plume", 1)[0], self.run_scene("plume", 2)[0])

    def test_unknown_scene_raises(self):
        with self.assertRaises(ValueError):
            get_scene("volcano")


if __name__ == "__main__":
    unittest.main()
