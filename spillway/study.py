"""Grid-convergence study: the same scene at several resolutions.

For each grid size the scene runs for the same simulated time with dye
decay and the global mass fixer switched off, so the reported numbers are
the solver's own:

* ``max_div``  -- largest post-projection divergence seen at any step,
* ``drift``    -- relative dye-mass error against the dye the sources put in,
* ``rise``     -- dye centroid height as a fraction of the box height,
* ``seconds``  -- wall-clock run time.

    python3 -m spillway.study --scene plume --sizes 16,32,48 --time 3
"""

from __future__ import annotations

import argparse
import sys
import time

from .scenes import SCENES, get_scene
from .solver import DYE_ADVECTION

__all__ = ["convergence", "main"]


def _centroid_y(sim):
    m = sim.dye_mass()
    if m <= 0.0:
        return 0.0
    nx = sim.nx
    return sum((c // nx + 0.5) * d for c, d in enumerate(sim.dye)) / m / sim.ny


def convergence(scene_name="plume", sizes=(16, 32, 48), sim_time=3.0, seed=0,
                advection="flux", report=None, vorticity=0.0):
    """Run ``scene_name`` for ``sim_time`` seconds at every size; return a
    list of result dicts (one per size)."""
    if sim_time <= 0.0:
        raise ValueError("simulated time must be positive")
    if vorticity < 0.0:
        raise ValueError("vorticity must be >= 0")
    if advection not in DYE_ADVECTION:
        raise ValueError("unknown advection %r" % advection)
    rows = []
    for n in sizes:
        if n < 8:
            raise ValueError("grid sizes must be at least 8")
        scene = get_scene(scene_name, n=n, seed=seed)
        sim = scene.make_solver()
        sim.conserve_dye = False
        sim.dye_decay = 0.0
        sim.dye_advection = advection
        sim.vorticity = vorticity
        steps = max(1, int(round(sim_time / sim.dt)))
        injected = sim.dye_mass()
        worst = sim.max_divergence() if scene_name == "calm" else 0.0
        t0 = time.time()
        for frame in range(steps):
            before = sim.dye_mass()
            scene.sources(sim, frame)
            injected += sim.dye_mass() - before
            sim.step()
            worst = max(worst, sim.max_divergence())
        row = {"n": n, "steps": steps, "max_div": worst,
               "drift": (sim.dye_mass() - injected) / injected if injected > 0 else 0.0,
               "rise": _centroid_y(sim), "seconds": time.time() - t0}
        rows.append(row)
        if report:
            report(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spillway.study", description="Grid-convergence study")
    ap.add_argument("--scene", default="plume", choices=sorted(SCENES))
    ap.add_argument("--sizes", default="16,32,48", help="comma-separated grid sizes")
    ap.add_argument("--time", type=float, default=3.0, help="simulated seconds per run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--advection", choices=DYE_ADVECTION, default="flux")
    ap.add_argument("--vorticity", type=float, default=0.0, help="vorticity confinement strength")
    args = ap.parse_args(argv)
    try:
        sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
        if not sizes:
            raise ValueError
    except ValueError:
        ap.error("--sizes must be a comma-separated list of integers")
    print("spillway study: scene=%s time=%.2fs advection=%s vorticity=%g (decay and mass fixer off)"
          % (args.scene, args.time, args.advection, args.vorticity))
    print("     n  steps     max|div|   mass drift    rise   seconds")

    def report(r):
        print("  %4d  %5d   %10.1e   %+10.2e   %5.3f   %7.1f"
              % (r["n"], r["steps"], r["max_div"], r["drift"], r["rise"], r["seconds"]))
        sys.stdout.flush()

    try:
        convergence(args.scene, sizes, args.time, args.seed, args.advection, report, args.vorticity)
    except ValueError as exc:
        ap.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
