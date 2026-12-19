"""Command-line runner: simulate a scene and write an HTML player.

    python3 -m spillway.run --scene plume --frames 240 --out player.html
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

from .scenes import SCENES, get_scene, parse_obstacle_map
from .solver import DYE_ADVECTION
from .viewer import write_player


MIN_SIZE, MAX_SIZE = 12, 160


def validate(frames, n, substeps):
    if frames < 1:
        raise ValueError("--frames must be at least 1")
    if not MIN_SIZE <= n <= MAX_SIZE:
        raise ValueError("--size must be between %d and %d cells" % (MIN_SIZE, MAX_SIZE))
    if substeps < 1:
        raise ValueError("--substeps must be at least 1")


def simulate(scene_name="plume", frames=240, n=64, seed=0, substeps=1,
             progress=None, advection=None, vorticity=None, obstacle_map=None,
             state_path=None):
    """Run a scene; return (meta, dye_frames, solid_mask, stats).

    ``obstacle_map`` is ASCII art (``#`` = solid) added to the scene's own
    obstacles.  ``vorticity`` sets the vorticity-confinement strength.  ``advection`` overrides the solver's dye transport scheme
    (``"semi-lagrangian"`` or ``"flux"``).
    """
    validate(frames, n, substeps)
    scene = get_scene(scene_name, n=n, seed=seed)
    sim = scene.make_solver()
    if obstacle_map is not None:
        extra = parse_obstacle_map(obstacle_map, n)
        sim.set_solid([a or b for a, b in zip(sim.solid, extra)])
        sim.project()
    if advection is not None:
        if advection not in DYE_ADVECTION:
            raise ValueError("unknown advection %r (choose from %s)" % (advection, ", ".join(DYE_ADVECTION)))
        sim.dye_advection = advection
    if vorticity is not None:
        if vorticity < 0.0:
            raise ValueError("--vorticity must be >= 0")
        sim.vorticity = vorticity
    dye_frames, dye2_frames, stats = [], [], []
    for frame in range(frames):
        for _ in range(substeps):
            scene.sources(sim, frame)
            sim.step()
        dye_frames.append(list(sim.dye))
        if scene.two_dyes:
            dye2_frames.append(list(sim.dye2))
        stats.append({"t": round(sim.time, 4),
                      "mass": round(sim.dye_mass() + sim.dye2_mass(), 4),
                      "ke": round(sim.kinetic_energy(), 3),
                      "div": float("%.3g" % sim.max_divergence())})
        if progress:
            progress(frame + 1, frames, sim)
    meta = {"scene": scene.name, "description": scene.description,
            "nx": sim.nx, "ny": sim.ny, "dt": sim.dt * substeps, "seed": seed,
            "advection": sim.dye_advection}
    if state_path:
        sim.save_state(state_path)
    if scene.two_dyes:
        meta["frames2"] = dye2_frames
    return meta, dye_frames, list(sim.solid), stats


STAT_KEYS = ("frame", "t", "mass", "ke", "div")


def write_stats(path, meta, stats):
    """Write per-frame statistics as CSV (``.csv``) or JSON (anything else)."""
    rows = [dict(frame=k + 1, **s) for k, s in enumerate(stats)]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        if path.lower().endswith(".csv"):
            w = csv.writer(fh)
            w.writerow(STAT_KEYS)
            for r in rows:
                w.writerow([r[k] for k in STAT_KEYS])
        else:
            meta = dict((k, v) for k, v in meta.items() if k != "frames2")
            json.dump({"meta": meta, "frames": rows}, fh, indent=1)
            fh.write("\n")
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spillway",
                                 description="Stable-fluids 2-D solver with HTML playback")
    ap.add_argument("--scene", default="plume", choices=sorted(SCENES))
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--size", type=int, default=64, help="grid cells per side (64 or 96)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--substeps", type=int, default=1, help="solver steps per recorded frame")
    ap.add_argument("--out", default="player.html")
    ap.add_argument("--advection", choices=DYE_ADVECTION, default=None,
                    help="dye transport: flux (conservative) or semi-lagrangian")
    ap.add_argument("--vorticity", type=float, default=None,
                    help="vorticity confinement strength (0 = off; 0.3-1 keeps eddies alive)")
    ap.add_argument("--obstacles", metavar="FILE",
                    help="ASCII obstacle map ('#' = solid, first line = top) stretched over the grid")
    ap.add_argument("--save-state", metavar="FILE",
                    help="write the final solver state as JSON (FluidSolver.load_state continues it)")
    ap.add_argument("--stats", metavar="FILE",
                    help="also write per-frame stats (time, dye mass, energy, divergence) as .csv or .json")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    try:
        validate(args.frames, args.size, args.substeps)
        if args.vorticity is not None and args.vorticity < 0:
            raise ValueError("--vorticity must be >= 0")
        obstacle_map = None
        if args.obstacles:
            with open(args.obstacles, encoding="utf-8") as fh:
                obstacle_map = fh.read()
            parse_obstacle_map(obstacle_map, args.size)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))

    t0 = time.time()

    def progress(i, total, sim):
        if not args.quiet and (i % 40 == 0 or i == total):
            print("  frame %4d/%d  t=%6.2fs  dye=%8.2f  max|div|=%.1e  (%.1fs)"
                  % (i, total, sim.time, sim.dye_mass(), sim.max_divergence(),
                     time.time() - t0))
            sys.stdout.flush()

    print("spillway: scene=%s grid=%dx%d frames=%d seed=%d advection=%s"
          % (args.scene, args.size, args.size, args.frames, args.seed, args.advection or "flux"))
    meta, frames, solid, stats = simulate(args.scene, args.frames, args.size,
                                          args.seed, args.substeps, progress, args.advection,
                                          args.vorticity, obstacle_map, args.save_state)
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    size = write_player(args.out, meta, frames, solid, stats)
    print("wrote %s (%.0f KB) in %.1fs" % (args.out, size / 1024.0, time.time() - t0))
    if args.save_state:
        print("wrote %s (solver state after %d steps)" % (args.save_state, args.frames * args.substeps))
    if args.stats:
        stats_dir = os.path.dirname(args.stats)
        if stats_dir:
            os.makedirs(stats_dir, exist_ok=True)
        print("wrote %s (%d frames of stats)" % (args.stats, write_stats(args.stats, meta, stats)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
