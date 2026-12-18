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
byte per cell, and embeds it (base64) in a single `player.html` with
play/pause, stepping, speed control, a frame scrubber, colour maps and live
per-frame statistics.

## Features

- **MAC-grid solver** (`spillway/solver.py`)
  - implicit diffusion of velocity (viscosity) and dye with Gauss-Seidel sweeps
  - semi-Lagrangian advection with a midpoint (RK2) backtrace and bilinear sampling
  - exact pressure projection via `BandedCholesky` (divergence ~1e-14)
  - solid obstacle cells: faces touching a solid are held at zero velocity,
    the pressure equation uses Neumann conditions there
  - buoyancy force proportional to dye density (positive = rising smoke,
    negative = sinking dense dye) and optional dye decay
  - optional global dye-mass fixer (on by default) that undoes the slow,
    systematic mass bleed of semi-Lagrangian advection in swirling flow
  - diagnostics: per-cell divergence, dye mass, kinetic energy, cell-centred velocity
- **Scenes** (`spillway/scenes.py`)
  - `plume`: hot smoke rising from a wobbling floor nozzle
  - `obstacles`: a plume deflected by a cylinder and an inclined baffle
  - `drops`: dense dye drops sinking and splashing in still water
  - `calm`: a closed box with a dye blob and a shear swirl and no sources
    (useful for conservation experiments)
- **Runner** (`spillway/run.py`): `--scene`, `--frames`, `--size`, `--seed`,
  `--substeps`, `--out`; prints progress, dye mass and max divergence
- **Player** (`spillway/viewer.py`): single-file HTML, one byte per cell per
  frame, ember / ice / mono colour maps with a legend, obstacle shading,
  dye-mass and kinetic-energy chart with a playhead
- **Tests**: 22 `unittest` cases covering the Cholesky solver, projection,
  obstacles, walls, conservation, buoyancy, determinism and the HTML output

## Requirements

- Python 3.9 or newer (developed against 3.9.6)
- No third-party packages
- Any modern browser to view the players

## Usage

Run a scene and write a player:

```
$ python3 -m spillway.run --scene plume --frames 240 --out players/plume.html
spillway: scene=plume grid=64x64 frames=240 seed=0
  frame   40/240  t=  2.00s  dye=  867.07  max|div|=1.4e-14  (8.1s)
  frame   80/240  t=  4.00s  dye= 1714.63  max|div|=3.5e-14  (14.8s)
  frame  120/240  t=  6.00s  dye= 2543.02  max|div|=2.2e-14  (21.9s)
  frame  160/240  t=  8.00s  dye= 3356.18  max|div|=6.8e-14  (30.6s)
  frame  200/240  t= 10.00s  dye= 4153.19  max|div|=2.3e-14  (39.3s)
  frame  240/240  t= 12.00s  dye= 4932.10  max|div|=3.2e-14  (47.7s)
wrote players/plume.html (1308 KB) in 48.6s
```

`python3 -m spillway ...` takes the same arguments. Other examples:

```
$ python3 -m spillway --scene obstacles --frames 240 --out players/obstacles.html
$ python3 -m spillway --scene drops --frames 120 --size 48 --out out/drops.html
wrote out/drops.html (378 KB) in 14.0s
$ python3 -m spillway --scene calm --frames 60 --size 32 --out out/calm.html
  frame   40/60  t=  2.00s  dye=   76.00  max|div|=9.0e-16  (1.5s)
  frame   60/60  t=  3.00s  dye=   76.00  max|div|=8.0e-16  (2.2s)
wrote out/calm.html (93 KB) in 2.3s
```

The `calm` run shows dye mass held at exactly its starting value while the
divergence stays at round-off. A 64x64, 240-frame run takes about 50 seconds;
each frame costs about 1.3 KB in the player, so 240 frames come to about 1.3 MB.

Options:

| flag | default | meaning |
|------|---------|---------|
| `--scene` | `plume` | `plume`, `obstacles`, `drops` or `calm` |
| `--frames` | 240 | number of recorded frames |
| `--size` | 64 | grid cells per side (96 works too, about 2.5x slower) |
| `--seed` | 0 | seed for nozzle jitter and drop schedule |
| `--substeps` | 1 | solver steps per recorded frame |
| `--out` | `player.html` | output file (directories are created) |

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
Ran 22 tests in 11.9s

OK
```

What is checked:

- `BandedCholesky` solves a known system and rejects an indefinite matrix
- divergence after projection is below 1e-4 for random fields, with and without
  obstacles, and at every step of a plume run; projection is idempotent
- velocity inside obstacles and normal flow through outer walls stay at zero
- dye mass: raw advection is roughly conserved (within 15% under a strong swirl),
  the mass fixer keeps it to 1e-9, and diffusion alone conserves it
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
6. dye diffusion, advection, mass fix, decay

One pressure cell is pinned to zero to remove the constant null space of the
closed-box Laplacian. Its own equation holds automatically, because in a closed
box the divergence summed over all cells is identically zero.

## Roadmap

- vorticity confinement to keep small eddies alive at low resolution
- MacCormack / BFECC advection for sharper dye
- open (outflow) boundaries and inflow jets
- temperature as a separate field from smoke density
- a second dye colour and per-pen colour mixing in the player
- interactive mode: paint obstacles in the browser and replay a fresh run

## License

MIT. See [LICENSE](LICENSE).
