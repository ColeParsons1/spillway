"""Command-line runner: simulate a scene and write an HTML player.

    python3 -m spillway.run --scene plume --frames 240 --out player.html
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from .scenes import SCENES, get_scene
from .viewer import write_player


def simulate(scene_name="plume", frames=240, n=64, seed=0, substeps=1,
             progress=None):
    """Run a scene; return (meta, dye_frames, solid_mask, stats)."""
    scene = get_scene(scene_name, n=n, seed=seed)
    sim = scene.make_solver()
    dye_frames, stats = [], []
    for frame in range(frames):
        for _ in range(substeps):
            scene.sources(sim, frame)
            sim.step()
        dye_frames.append(list(sim.dye))
        stats.append({"t": round(sim.time, 4),
                      "mass": round(sim.dye_mass(), 4),
                      "ke": round(sim.kinetic_energy(), 3),
                      "div": float("%.3g" % sim.max_divergence())})
        if progress:
            progress(frame + 1, frames, sim)
    meta = {"scene": scene.name, "description": scene.description,
            "nx": sim.nx, "ny": sim.ny, "dt": sim.dt * substeps, "seed": seed}
    return meta, dye_frames, list(sim.solid), stats


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spillway",
                                 description="Stable-fluids 2-D solver with HTML playback")
    ap.add_argument("--scene", default="plume", choices=sorted(SCENES))
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--size", type=int, default=64, help="grid cells per side (64 or 96)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--substeps", type=int, default=1, help="solver steps per recorded frame")
    ap.add_argument("--out", default="player.html")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()

    def progress(i, total, sim):
        if not args.quiet and (i % 40 == 0 or i == total):
            print("  frame %4d/%d  t=%6.2fs  dye=%8.2f  max|div|=%.1e  (%.1fs)"
                  % (i, total, sim.time, sim.dye_mass(), sim.max_divergence(),
                     time.time() - t0))
            sys.stdout.flush()

    print("spillway: scene=%s grid=%dx%d frames=%d seed=%d"
          % (args.scene, args.size, args.size, args.frames, args.seed))
    meta, frames, solid, stats = simulate(args.scene, args.frames, args.size,
                                          args.seed, args.substeps, progress)
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    size = write_player(args.out, meta, frames, solid, stats)
    print("wrote %s (%.0f KB) in %.1fs" % (args.out, size / 1024.0, time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
