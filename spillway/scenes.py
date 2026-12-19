"""Ready-made scenes: initial conditions, obstacles and per-frame sources."""

from __future__ import annotations

import math
import random

from .solver import FluidSolver


class Scene:
    name = "base"
    description = ""
    dt = 0.05

    def __init__(self, n: int = 64, seed: int = 0):
        self.n = n
        self.seed = seed
        self.rng = random.Random(seed)

    def obstacles(self, n):
        return [False] * (n * n)

    def make_solver(self) -> FluidSolver:
        n = self.n
        return FluidSolver(n, n, dt=self.dt, viscosity=self.viscosity,
                           diffusion=self.diffusion, buoyancy=self.buoyancy,
                           dye_decay=self.dye_decay, solid=self.obstacles(n),
                           heat_buoyancy=self.heat_buoyancy, cooling=self.cooling)

    viscosity = 0.0
    diffusion = 0.0
    buoyancy = 0.0
    dye_decay = 0.0
    heat_buoyancy = 0.0
    cooling = 0.0
    two_dyes = False

    def sources(self, sim: FluidSolver, frame: int):
        pass


def disc_mask(n, cx, cy, r, mask=None):
    mask = mask if mask is not None else [False] * (n * n)
    for j in range(n):
        for i in range(n):
            if (i + 0.5 - cx) ** 2 + (j + 0.5 - cy) ** 2 <= r * r:
                mask[j * n + i] = True
    return mask


def bar_mask(n, x0, y0, x1, y1, half_width, mask=None):
    """Thick line segment from (x0, y0) to (x1, y1)."""
    mask = mask if mask is not None else [False] * (n * n)
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy
    for j in range(n):
        for i in range(n):
            px, py = i + 0.5, j + 0.5
            t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / L2))
            qx, qy = x0 + t * dx, y0 + t * dy
            if (px - qx) ** 2 + (py - qy) ** 2 <= half_width ** 2:
                mask[j * n + i] = True
    return mask


class Plume(Scene):
    """A hot, buoyant smoke plume rising from a nozzle on the floor."""
    name = "plume"
    description = "Buoyant smoke plume rising from a floor nozzle"
    buoyancy = 3.0
    diffusion = 0.002
    dye_decay = 0.01

    def sources(self, sim, frame):
        n = self.n
        s = n / 64.0
        # a gentle sideways wobble seeds the Kelvin-Helmholtz roll-up
        wob = 1.5 * math.sin(frame * 0.13) + self.rng.uniform(-0.5, 0.5)
        sim.add_dye(n / 2 + wob * s, 5 * s, 3.5 * s, 0.6)
        sim.add_velocity(n / 2 + wob * s, 5 * s, 3.5 * s, wob * 0.8, 9.0 * s)


class Obstacles(Scene):
    """A plume deflected by a cylinder and an inclined baffle."""
    name = "obstacles"
    description = "Plume deflected by a cylinder and an inclined baffle"
    buoyancy = 3.0
    diffusion = 0.002
    dye_decay = 0.01

    def obstacles(self, n):
        s = n / 64.0
        mask = disc_mask(n, 26 * s, 26 * s, 6 * s)
        bar_mask(n, 36 * s, 44 * s, 54 * s, 50 * s, 1.6 * s, mask)
        return mask

    def sources(self, sim, frame):
        n = self.n
        s = n / 64.0
        jitter = self.rng.uniform(-0.4, 0.4)
        sim.add_dye(24 * s + jitter, 5 * s, 3.0 * s, 0.6)
        sim.add_velocity(24 * s + jitter, 5 * s, 3.0 * s, 0.0, 9.0 * s)


class DyeDrops(Scene):
    """Dense dye drops fall into still fluid and splash off the floor."""
    name = "drops"
    description = "Dense dye drops sinking and splashing in still water"
    buoyancy = -6.0
    diffusion = 0.001
    dye_decay = 0.0

    def __init__(self, n=64, seed=0):
        super().__init__(n, seed)
        self.schedule = {}
        frame = 0
        while frame < 10000:
            self.schedule[frame] = (self.rng.uniform(0.2, 0.8),
                                    self.rng.uniform(0.70, 0.88),
                                    self.rng.uniform(2.5, 4.0))
            frame += self.rng.randint(35, 55)

    def sources(self, sim, frame):
        drop = self.schedule.get(frame)
        if drop is not None:
            n = self.n
            fx, fy, r = drop
            sim.add_dye(fx * n, fy * n, r * n / 64.0, 1.0)


class Mixing(Scene):
    """Two dye colours wound together by a rotating stirrer."""
    name = "mixing"
    description = "Two dye colours wound into a spiral by a central stirrer"
    diffusion = 0.0005
    two_dyes = True
    omega = 2.2          # stirrer angular speed (rad/s)

    def make_solver(self):
        sim = super().make_solver()
        n = self.n
        sim.add_dye(n * 0.3, n * 0.5, n * 0.14, 1.0, channel=0)
        sim.add_dye(n * 0.7, n * 0.5, n * 0.14, 1.0, channel=1)
        return sim

    def sources(self, sim, frame):
        # spin a disc of fluid like a paddle; a slow wobble of its centre
        # breaks the symmetry so the spiral arms fold into each other
        n = self.n
        cx = n * 0.5 + n * 0.04 * math.sin(frame * 0.07)
        cy = n * 0.5 + n * 0.04 * math.cos(frame * 0.05) + self.rng.uniform(-0.01, 0.01) * n
        r2 = (n * 0.22) ** 2
        w = self.omega
        nx, nu = sim.nx, sim.nx + 1
        uo, vo = set(sim.u_open), set(sim.v_open)
        for f in uo:
            j, i = divmod(f, nu)
            dx, dy = i - cx, j + 0.5 - cy
            if dx * dx + dy * dy <= r2:
                sim.u[f] = -w * dy
        for f in vo:
            j, i = divmod(f, nx)
            dx, dy = i + 0.5 - cx, j - cy
            if dx * dx + dy * dy <= r2:
                sim.v[f] = w * dx


class CoolingSmoke(Scene):
    """Passive smoke carried up by heat that cools on the way."""
    name = "smoke"
    description = "Passive smoke lifted by heat that cools as it rises"
    diffusion = 0.002
    heat_buoyancy = 6.0
    cooling = 1.5

    def sources(self, sim, frame):
        n = self.n
        s = n / 64.0
        wob = 1.0 * math.sin(frame * 0.11) + self.rng.uniform(-0.4, 0.4)
        x = n / 2 + wob * s
        sim.add_dye(x, 5 * s, 3.0 * s, 0.5)
        sim.add_heat(x, 5 * s, 3.0 * s, 1.0)
        sim.add_velocity(x, 5 * s, 3.0 * s, 0.0, 4.0 * s)


class Calm(Scene):
    """No sources at all: a closed box for conservation experiments."""
    name = "calm"
    description = "Closed box with an initial dye blob and a swirl, no sources"
    diffusion = 0.0

    def make_solver(self):
        sim = super().make_solver()
        n = self.n
        sim.add_dye(n * 0.5, n * 0.5, n * 0.15, 1.0)
        sim.add_velocity(n * 0.5, n * 0.35, n * 0.12, 6.0, 0.0)
        sim.add_velocity(n * 0.5, n * 0.65, n * 0.12, -6.0, 0.0)
        sim.project()
        return sim


def parse_obstacle_map(text, n):
    """Solid mask (row-major, y up) from ASCII art scaled to an n x n grid.

    ``#`` (or ``X``/``@``) marks solid, anything else is fluid; the first
    line is the top of the box.  Lines may differ in length (short lines are
    fluid on the right) and the art is stretched nearest-neighbour to fit.
    """
    lines = [l.rstrip("\n\r") for l in text.splitlines()]
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        raise ValueError("obstacle map is empty")
    rows, cols = len(lines), max(len(l) for l in lines)
    if cols == 0:
        raise ValueError("obstacle map is empty")
    mask = [False] * (n * n)
    for j in range(n):
        r = lines[rows - 1 - min(rows - 1, int((j + 0.5) * rows / n))]
        for i in range(n):
            c = int((i + 0.5) * cols / n)
            if c < len(r) and r[c] in "#X@":
                mask[j * n + i] = True
    if all(mask):
        raise ValueError("obstacle map leaves no fluid")
    return mask


SCENES = {cls.name: cls for cls in (Plume, Obstacles, DyeDrops, Mixing, CoolingSmoke, Calm)}


def get_scene(name: str, n: int = 64, seed: int = 0) -> Scene:
    try:
        return SCENES[name](n=n, seed=seed)
    except KeyError:
        raise ValueError("unknown scene %r (choose from %s)"
                         % (name, ", ".join(sorted(SCENES))))
