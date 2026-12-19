# Spillway

A 2-D stable-fluids solver written in pure Python (standard library only),
with semi-Lagrangian advection, an exact pressure projection, buoyant dye,
solid obstacles, and self-contained HTML canvas playback.

![scenes](https://img.shields.io/badge/scenes-plume%20%7C%20obstacles%20%7C%20drops%20%7C%20calm-ff9f43)
![deps](https://img.shields.io/badge/dependencies-none-54a0ff)

## Overview

Spillway follows Jos Stam's *Stable Fluids* recipe (diffuse, advect, project)
on a staggered **MAC grid**: pressure and dye at cell centres, x-velocity on
vertical faces, y-velocity on horizontal faces. Because the MAC divergence and
the 5-point Laplacian are consistent, solving the pressure Poisson equation
exactly gives a velocity field whose discrete divergence is zero to round-off
(around 1e-14 in practice).

The Poisson matrix depends only on the obstacle layout, so Spillway factors it
once with a **banded Cholesky** decomposition (bandwidth = grid width). After
that each projection is a forward and a back substitution. On a 64x64 grid the
factorisation takes about a second and every solve takes tens of milliseconds,
which is faster than iterating Gauss-Seidel to the same accuracy in pure Python.

A simulation run records every frame of the dye field, quantises it to one
byte per cell, delta-encodes each frame against the previous one,
zlib-compresses the lot and embeds it (base64) in a single `player.html` with
play/pause, stepping, speed control, a frame scrubber, colour maps and live
per-frame statistics.

## The hard system

The core engine is the **incompressibility solver** — the exact pressure
projection in `spillway/solver.py` that makes the velocity field
divergence-free on the staggered MAC grid.

The hard problem it must get right: **numerical correctness of a real fluid
solver.** A pretty animation is easy; what is hard is that the discrete
physics holds after every step:

- **Post-projection divergence below tolerance.** Because the MAC
  divergence and the 5-point Laplacian are discretically consistent and the
  Poisson system is solved exactly (banded Cholesky, not iterated to
  convergence), the achieved divergence is at *round-off*, not merely under
  a threshold. The tests assert `< 1e-4`; the measured value is
  **1.1e-14 on a 96x96 grid with an obstacle** and 3.2e-14 as the running
  maximum over a full 240-frame plume run — about ten orders of magnitude
  inside the asserted bar. Projection is idempotent, and stays this clean
  with obstacles (Neumann conditions) and at every step of a run.
- **Dye mass is conserved by the transport itself.** The default dye
  scheme is conservative flux-form advection (MUSCL, minmod limiter) through
  the MAC faces, so mass is conserved to round-off with no global
  correction: below 1e-12 relative in the tests (scenes with sources and
  obstacles, mass fixer off) and about 1e-15 across 16-64 cell grids in the
  convergence study. Raw semi-Lagrangian advection, still available, drifts
  by up to 16% in a strong swirl and needs the global mass fixer.
- **Obstacle boundaries respected.** Velocity inside and on obstacles is
  exactly zero and outer walls admit no normal flow (both tested).
- **Determinism.** Identical seeds give identical fields and
  byte-identical HTML; the committed `players/plume.html` regenerates
  byte-identically from `python3 -m spillway.run --scene plume --frames
  240` (re-verified 2026-12-18).

**How it is scored** — the test suite:

```
$ python3 -m unittest discover -s tests
...
Ran 67 tests in 33.729s

OK
```

67 tests, all passing (measured 2026-12-19): the Cholesky solver against a
known system, against dense solves of random SPD band matrices, and
rejecting indefinite matrices; split boxes and sealed pockets (one pressure
pin per fluid region); divergence below
tolerance for random fields / with obstacles / during a plume run,
projection idempotence, obstacle and wall boundary conditions, the three
mass-conservation cases, downstream transport, sinking drops, seed
determinism and byte-identical HTML, and player encoding; plus the flux
dye scheme's round-off mass bar, positivity and boundedness, the second dye
channel, heat and cooling, vorticity confinement, state save/restore, the
convergence study, ASCII obstacle maps, stats export and CLI validation.

**Scale (measured):** 64x64 grids at 240 frames — a full run records in
**50 s** (the committed player is exactly this run, byte-identical);
96x96 grids run at **2.2 solver steps/s** (20 steps in 9.2 s with an
obstacle cylinder, divergence still ~1e-14); the `calm` 32x32 scene runs
60 steps in 2.2 s. Hundreds of frames per player at under one byte per cell per
frame. The bar is divergence at round-off at every grid size and frame
count; verified at 16-96 cells per side and the sample runs above.

## Features

- **MAC-grid solver** (`spillway/solver.py`)
  - implicit diffusion of velocity (viscosity) and dye with Gauss-Seidel sweeps
  - semi-Lagrangian velocity advection with a midpoint (RK2) backtrace and bilinear sampling
  - exact pressure projection via `BandedCholesky` (divergence ~1e-14)
  - solid obstacle cells: faces touching a solid are held at zero velocity,
    the pressure equation uses Neumann conditions there
  - buoyancy force proportional to dye density (positive = rising smoke,
    negative = sinking dense dye) and optional dye decay
  - optional semi-Lagrangian dye transport (`dye_advection="semi-lagrangian"`)
    with a global dye-mass fixer that undoes its slow, systematic mass bleed
    in swirling flow
  - conservative flux-form dye transport (`dye_advection="flux"`, the
    default): MUSCL
    reconstruction with a minmod limiter through the open MAC faces,
    sub-cycled to a Courant limit of 0.5, which conserves mass to round-off
    with no fixer (measured 7e-16 relative drift over 60 `calm` steps at
    32x32, against 16% for raw semi-Lagrangian), never produces negative dye
    or new maxima, and never leaks dye into obstacles
  - a second dye colour (`add_dye(..., channel=1)`, `dye2`): transported,
    diffused, decayed and (for the semi-Lagrangian scheme) mass-fixed
    separately, and buoyant like the first; it costs nothing until used
  - a temperature field separate from the smoke (`add_heat`, `heat_buoyancy`,
    `cooling`): heat is transported like dye, conserved by the flux scheme,
    lifts the fluid, and relaxes toward ambient by Newtonian cooling, so
    smoke can be passive while the heat that carries it fades
  - vorticity confinement (`vorticity=eps`, off by default): a force along
    N x omega that re-energises eddies smeared out by numerical dissipation;
    applied before projection, so divergence stays at round-off (in the
    `calm` box, eps 0.5 keeps over 1.2x the enstrophy after 40 steps)
  - diagnostics: per-cell vorticity (`curl()`), divergence, dye mass, kinetic energy, cell-centred velocity
- **Scenes** (`spillway/scenes.py`)
  - `plume`: hot smoke rising from a wobbling floor nozzle
  - `obstacles`: a plume deflected by a cylinder and an inclined baffle
  - `drops`: dense dye drops sinking and splashing in still water
  - `mixing`: two dye colours wound into a spiral by a wobbling central
    stirrer; both stay conserved to round-off while they interleave
  - `smoke`: passive smoke lifted only by the heat injected with it, which
    cools at 1.5/s; the heat content settles where cooling balances the
    source while the smoke keeps accumulating
  - `calm`: a closed box with a dye blob and a shear swirl and no sources
    (useful for conservation experiments)
- **Runner** (`spillway/run.py`): `--scene`, `--frames`, `--size`, `--seed`,
  `--substeps`, `--out`, `--stats`; prints progress, dye mass and max divergence
- **Player** (`spillway/viewer.py`): single-file HTML, one byte per cell per
  frame, delta-encoded and zlib-compressed (about 4.5x smaller), ember / ice / mono colour maps with a legend, obstacle shading,
  dye-mass and kinetic-energy chart with a playhead; two-dye runs are drawn
  as additive orange and cyan, so interleaved dye mixes toward white
- **Tests**: 67 `unittest` cases covering the Cholesky solver, projection,
  obstacles, walls, conservation, buoyancy, heat, both dye channels,
  determinism, state save/restore and the HTML output

## Requirements

- Python 3.9 or newer (developed against 3.9.6)
- No third-party packages
- Any modern browser to view the players

## Usage

Run a scene and write a player:

```
$ python3 -m spillway.run --scene plume --frames 240 --out players/plume.html
spillway: scene=plume grid=64x64 frames=240 seed=0 advection=flux
  frame   40/240  t=  2.00s  dye=  867.07  max|div|=1.2e-14  (8.4s)
  frame   80/240  t=  4.00s  dye= 1714.63  max|div|=1.6e-14  (16.5s)
  frame  120/240  t=  6.00s  dye= 2543.02  max|div|=4.1e-14  (24.7s)
  frame  160/240  t=  8.00s  dye= 3356.18  max|div|=2.4e-14  (32.9s)
  frame  200/240  t= 10.00s  dye= 4153.19  max|div|=2.1e-14  (41.0s)
  frame  240/240  t= 12.00s  dye= 4932.10  max|div|=3.4e-14  (49.3s)
wrote players/plume.html (289 KB) in 50.5s
```

`python3 -m spillway ...` takes the same arguments. Other examples:

```
$ python3 -m spillway --scene obstacles --frames 240 --out players/obstacles.html
$ python3 -m spillway --scene drops --frames 120 --size 48 --out out/drops.html
wrote out/drops.html (32 KB) in 13.5s
$ python3 -m spillway --scene calm --frames 60 --size 32 --out out/calm.html
spillway: scene=calm grid=32x32 frames=60 seed=0 advection=flux
  frame   40/60  t=  2.00s  dye=   76.00  max|div|=9.0e-16  (1.5s)
  frame   60/60  t=  3.00s  dye=   76.00  max|div|=8.0e-16  (2.2s)
wrote out/calm.html (20 KB) in 2.3s
```

The `calm` run shows dye mass held at exactly its starting value while the
divergence stays at round-off. A 64x64, 240-frame run takes about 50
seconds (50.4 s measured 2026-12-19);
frames are delta-encoded and deflated (the browser inflates them with its built-in
`DecompressionStream`), so the 240-frame plume player is 288 KB instead of the
1.3 MB a raw byte-per-cell encoding needs.

Options:

| flag | default | meaning |
|------|---------|---------|
| `--scene` | `plume` | `plume`, `obstacles`, `drops`, `mixing`, `smoke` or `calm` |
| `--frames` | 240 | number of recorded frames (at least 1) |
| `--size` | 64 | grid cells per side, 12-160 (96 works too, about 2.5x slower) |
| `--seed` | 0 | seed for nozzle jitter and drop schedule |
| `--substeps` | 1 | solver steps per recorded frame (at least 1) |
| `--vorticity` | 0 | vorticity confinement strength (0.3-1 keeps small eddies alive) |
| `--obstacles FILE` | off | ASCII obstacle map (`#` = solid, first line = top) stretched over the grid and added to the scene's obstacles |
| `--save-state FILE` | off | write the final solver state as JSON for `FluidSolver.load_state` |
| `--stats FILE` | off | also write per-frame stats (time, dye mass, kinetic energy, max divergence) as `.csv` or `.json` |
| `--advection` | `flux` | dye transport: `flux` (conservative) or `semi-lagrangian` |
| `--out` | `player.html` | output file (directories are created) |

The `mixing` scene records both dye colours, and its player blends them
(the progress line shows the first colour's mass, held at its starting value):

```
$ python3 -m spillway --scene mixing --frames 160 --size 48 --out out/mixing.html
spillway: scene=mixing grid=48x48 frames=160 seed=0 advection=flux
  frame   40/160  t=  2.00s  dye=  140.00  max|div|=2.1e-14  (5.5s)
  frame   80/160  t=  4.00s  dye=  140.00  max|div|=2.7e-14  (11.0s)
  frame  120/160  t=  6.00s  dye=  140.00  max|div|=3.0e-14  (16.5s)
  frame  160/160  t=  8.00s  dye=  140.00  max|div|=1.2e-13  (22.2s)
wrote out/mixing.html (175 KB) in 23.1s
```

Any scene can be given extra obstacles drawn as ASCII art. `#`, `X` or `@` marks
solid, the first line is the top of the box, and the art is stretched to the grid
(nearest neighbour), so the same file works at any `--size`.
[`examples/funnel.txt`](examples/funnel.txt) puts a funnel and a baffle over the
plume:

```
$ python3 -m spillway --scene plume --frames 80 --size 48 --obstacles examples/funnel.txt --out out/funnel.html
spillway: scene=plume grid=48x48 frames=80 seed=0 advection=flux
  frame   40/80  t=  2.00s  dye=  512.51  max|div|=4.9e-15  (4.5s)
  frame   80/80  t=  4.00s  dye= 1012.51  max|div|=5.6e-15  (8.1s)
wrote out/funnel.html (33 KB) in 8.3s
```

Per-frame statistics can be saved for plotting or regression checks:

```
$ python3 -m spillway --scene calm --frames 60 --size 32 --out out/calm.html --stats out/calm.csv --quiet
spillway: scene=calm grid=32x32 frames=60 seed=0 advection=flux
wrote out/calm.html (20 KB) in 2.4s
wrote out/calm.csv (60 frames of stats)
$ head -3 out/calm.csv
frame,t,mass,ke,div
1,0.05,76.0,868.717,2e-15
2,0.1,76.0,841.788,3.3e-15
```

A `.json` path gets the same rows plus the run's metadata.

### Grid-convergence study

`spillway.study` runs one scene for the same simulated time at several grid
sizes with dye decay and the mass fixer off, and reports the solver's own
numbers: worst divergence, dye-mass drift against what the sources injected,
and how high the dye centroid rose. It uses the default flux transport unless
`--advection semi-lagrangian` is given, and `--vorticity` adds confinement:

```
$ python3 -m spillway.study --sizes 16,32,48,64 --time 3 --advection semi-lagrangian
spillway study: scene=plume time=3.00s advection=semi-lagrangian vorticity=0 (decay and mass fixer off)
     n  steps     max|div|   mass drift    rise   seconds
    16     60      8.9e-15    +5.32e-01   0.438       0.6
    32     60      1.6e-14    -1.72e-02   0.318       3.0
    48     60      2.9e-14    -7.32e-04   0.302       7.6
    64     60      3.5e-14    +8.44e-03   0.283      14.5
$ python3 -m spillway.study --sizes 16,32,48,64 --time 3
spillway study: scene=plume time=3.00s advection=flux vorticity=0 (decay and mass fixer off)
     n  steps     max|div|   mass drift    rise   seconds
    16     60      6.7e-15    +1.03e-15   0.420       0.5
    32     60      1.3e-14    +6.73e-16   0.353       2.8
    48     60      3.9e-14    -1.47e-16   0.322       7.1
    64     60      3.5e-14    +6.93e-16   0.293      13.3
```

Divergence is at round-off at every size. Raw semi-Lagrangian transport gains
53% mass on the coarse 16x16 grid and drifts by up to 2% at finer sizes; the flux scheme holds mass to round-off at
every size. The rise fraction converges as the grid refines.

### Library use

```python
from spillway import FluidSolver

sim = FluidSolver(64, 64, dt=0.05, buoyancy=3.0, diffusion=0.002)
for _ in range(100):
    sim.add_dye(32, 5, 3.5, 0.6)          # centre x, y, radius, amount
    sim.add_velocity(32, 5, 3.5, 0, 9.0)  # set velocity in a disc
    sim.step()
print(sim.max_divergence(), sim.dye_mass())
```

Pass `solid=[...]` (one bool per cell, row-major, y up) to add obstacles, or
call `sim.set_solid(mask)` later (this refactors the pressure matrix).

`sim.save_state(path)` / `FluidSolver.load_state(path)` (or `state()` /
`from_state()` for in-memory dicts) store the grid, parameters, velocities, both
dye fields, time and step count; a loaded solver continues bit for bit. The
runner's `--save-state` writes the state at the end of a run:

```
$ python3 -m spillway --scene plume --frames 40 --size 32 --quiet --out out/p.html --save-state out/plume-state.json
spillway: scene=plume grid=32x32 frames=40 seed=0 advection=flux
wrote out/p.html (17 KB) in 1.5s
wrote out/plume-state.json (solver state after 40 steps)
$ python3 -c "from spillway import FluidSolver
sim = FluidSolver.load_state('out/plume-state.json')
for _ in range(20): sim.step()
print(sim.steps, round(sim.time, 2), '%.1e' % sim.max_divergence(), round(sim.dye_mass(), 2))"
60 3.0 1.1e-14 219.89
```

## Viewing the output in a browser

The repository ships two pre-rendered players (`players/plume.html` and
`players/obstacles.html`) plus a small `index.html` that links them. From the
repository root:

```
python3 -m http.server 8000
```

then open <http://localhost:8000/> (or go straight to
<http://localhost:8000/players/plume.html>). The players are self-contained,
so double-clicking the file also works. Keyboard: space toggles play/pause.

## Tests

```
$ python3 -m unittest discover -s tests -v
...
Ran 67 tests in 33.729s

OK
```

What is checked:

- `BandedCholesky` solves a known system and rejects an indefinite matrix
- divergence after projection is below 1e-4 for random fields, with and without
  obstacles, and at every step of a plume run; projection is idempotent
- velocity inside obstacles and normal flow through outer walls stay at zero
- dye mass: the default flux-form transport conserves it to 1e-12 with the fixer
  off (scenes with sources and obstacles), never goes negative or overshoots, and
  keeps dye out of obstacles; raw semi-Lagrangian advection is roughly conserved
  (within 15% under a strong swirl), the mass fixer keeps it to 1e-9, and
  diffusion alone conserves it
- dye is carried downstream, dense drops sink
- identical seeds give identical fields and byte-identical HTML; different seeds differ
- the player embeds every frame, the obstacle mask and the stats

## How it works

Per step (`FluidSolver.step`):

1. buoyancy: `v += dt * buoyancy * dye` on open horizontal faces
2. viscous diffusion (implicit, Gauss-Seidel)
3. projection: build the divergence, solve `A p = -div` with the cached
   Cholesky factor, subtract the pressure gradient from open faces
4. semi-Lagrangian advection of u and v
5. projection again, so the stored field is always divergence free
6. dye diffusion, conservative flux-form advection (or semi-Lagrangian
   advection plus the global mass fix), decay

One pressure cell per connected fluid region is pinned to zero to remove the
constant null space of the closed-box Laplacian (an obstacle wall that splits the
box, or a ring that seals a pocket, creates extra regions, each with its own null
space). The pinned equations hold automatically, because in a sealed region the
divergence summed over its cells is identically zero.

## Roadmap

Most future milestones defend or sharpen the numerical correctness:

- **MacCormack / BFECC velocity advection** for sharper eddies, with the
  divergence and obstacle tests unchanged, and a higher-order limiter for
  the flux-form dye that keeps its round-off mass bar.
- **Open (outflow) boundaries** and inflow jets, with the pressure
  null-space handling re-proven (the closed-box pin no longer applies
  verbatim).
- Interactive mode: paint obstacles in the browser and replay a fresh run

## License

MIT. See [LICENSE](LICENSE).
