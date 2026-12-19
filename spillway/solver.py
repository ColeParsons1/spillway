"""Stam-style stable-fluids solver on a staggered (MAC) grid.

Layout (grid spacing h = 1, y axis points up, row-major storage):

* cell-centred fields (dye, pressure, solid mask): ``nx * ny`` entries,
  index ``j * nx + i``; cell (i, j) has centre (i + 0.5, j + 0.5).
* u (x-velocity) lives on vertical faces: ``(nx + 1) * ny`` entries, index
  ``j * (nx + 1) + i``; face (i, j) sits at (i, j + 0.5) between cells
  i - 1 and i.
* v (y-velocity) lives on horizontal faces: ``nx * (ny + 1)`` entries, index
  ``j * nx + i``; face (i, j) sits at (i + 0.5, j) between cells j - 1 and j.

A face is *open* when both neighbouring cells exist and are fluid. Closed
faces (outer walls and faces touching an obstacle) are held at zero velocity.

Each step performs the classic stable-fluids sequence:

1. add forces (buoyancy and scene sources),
2. diffuse velocity (implicit, Gauss-Seidel),
3. project (make divergence free),
4. advect velocity (semi-Lagrangian, RK2 backtrace, bilinear sampling),
5. project again,
6. diffuse and advect dye (conservative flux form by default; the
   semi-Lagrangian alternative has an optional global mass fixer).

The pressure Poisson equation is solved *exactly* with a banded Cholesky
factorisation that is computed once per obstacle layout. Because the MAC
divergence and the 5-point Laplacian are consistent, the discrete divergence
after projection is zero to round-off.
"""

from __future__ import annotations

import json
import math
from operator import mul


class BandedCholesky:
    """Cholesky factorisation of a symmetric positive-definite band matrix.

    ``rows`` is a list of dicts mapping column -> value for the *lower*
    triangle (including the diagonal) of each row. ``band`` is the lower
    bandwidth (max i - j with a nonzero entry).
    """

    def __init__(self, n: int, band: int, rows):
        self.n = n
        self.b = b = band
        L = [None] * n
        for i in range(n):
            Li = [0.0] * (b + 1)
            row = rows[i]
            lo = max(0, i - b)
            for j in range(lo, i + 1):
                # dot(L[i][k], L[j][k]) for k in [i-b, j-1]
                s = row.get(j, 0.0)
                if j == i:
                    s -= sum(map(mul, Li[0:b], Li[0:b]))
                elif j > i - b:
                    Lj = L[j]
                    m = j - i + b
                    s -= sum(map(mul, Li[0:m], Lj[i - j:b]))
                if j == i:
                    if s <= 0.0:
                        raise ValueError("matrix is not positive definite")
                    Li[b] = math.sqrt(s)
                else:
                    Li[j - i + b] = s / L[j][b]
            L[i] = Li
        self.L = L
        # Transposed band: U[i][m] = L[i + m][i]
        U = []
        for i in range(n):
            Ui = [0.0] * (b + 1)
            for m in range(b + 1):
                k = i + m
                if k < n:
                    Ui[m] = L[k][i - k + b]
            U.append(Ui)
        self.U = U

    def solve(self, rhs):
        n, b, L, U = self.n, self.b, self.L, self.U
        y = [0.0] * (n + b)  # padded: y[k + b]
        for i in range(n):
            Li = L[i]
            y[i + b] = (rhs[i] - sum(map(mul, Li[0:b], y[i:i + b]))) / Li[b]
        x = [0.0] * (n + b)  # padded at the end
        for i in range(n - 1, -1, -1):
            Ui = U[i]
            x[i] = (y[i + b] - sum(map(mul, Ui[1:b + 1], x[i + 1:i + b + 1]))) / Ui[0]
        return x[:n]


DYE_ADVECTION = ("semi-lagrangian", "flux")


class FluidSolver:
    """2-D incompressible fluid with a passive-but-buoyant dye field."""

    def __init__(self, nx: int = 64, ny: int = 64, dt: float = 0.05,
                 viscosity: float = 0.0, diffusion: float = 0.0,
                 buoyancy: float = 0.0, dye_decay: float = 0.0,
                 diffuse_iters: int = 8, solid=None, conserve_dye: bool = True,
                 dye_advection: str = "flux", vorticity: float = 0.0,
                 heat_buoyancy: float = 0.0, cooling: float = 0.0):
        if nx < 2 or ny < 2:
            raise ValueError("grid must be at least 2x2 cells")
        if not dt > 0.0:
            raise ValueError("time step dt must be positive")
        if viscosity < 0.0 or diffusion < 0.0:
            raise ValueError("viscosity and diffusion must be >= 0")
        if diffuse_iters < 1:
            raise ValueError("diffuse_iters must be at least 1")
        self.nx, self.ny = nx, ny
        self.dt = dt
        self.viscosity = viscosity
        self.diffusion = diffusion
        self.buoyancy = buoyancy
        self.dye_decay = dye_decay
        self.diffuse_iters = diffuse_iters
        self.conserve_dye = conserve_dye
        if dye_advection not in DYE_ADVECTION:
            raise ValueError("dye_advection must be one of %s" % ", ".join(DYE_ADVECTION))
        self.dye_advection = dye_advection
        if vorticity < 0.0:
            raise ValueError("vorticity confinement strength must be >= 0")
        self.vorticity = vorticity
        if cooling < 0.0:
            raise ValueError("cooling rate must be >= 0")
        self.heat_buoyancy = heat_buoyancy
        self.cooling = cooling
        self.last_dye_substeps = 1
        self.time = 0.0
        self.steps = 0
        n = nx * ny
        self.u = [0.0] * ((nx + 1) * ny)
        self.v = [0.0] * (nx * (ny + 1))
        self.dye = [0.0] * n
        self.dye2 = [0.0] * n      # second dye colour (passive, also buoyant)
        self._dye2_used = False
        self.temperature = [0.0] * n   # excess temperature, drives heat_buoyancy
        self._heat_used = False
        self.solid = [False] * n if solid is None else [bool(s) for s in solid]
        if len(self.solid) != n:
            raise ValueError("solid mask has wrong size")
        self._build_topology()

    # ------------------------------------------------------------------ setup
    def set_solid(self, solid):
        self.solid = [bool(s) for s in solid]
        self._build_topology()

    def _build_topology(self):
        nx, ny = self.nx, self.ny
        solid = self.solid
        nu = nx + 1

        def fluid(i, j):
            return 0 <= i < nx and 0 <= j < ny and not solid[j * nx + i]

        # open faces
        self.u_open = [j * nu + i for j in range(ny) for i in range(nu)
                       if fluid(i - 1, j) and fluid(i, j)]
        self.v_open = [j * nx + i for j in range(ny + 1) for i in range(nx)
                       if fluid(i, j - 1) and fluid(i, j)]
        self.fluid_cells = [c for c in range(nx * ny) if not solid[c]]

        # per-cell face indices (left, right, bottom, top)
        self.c_left = [j * nu + i for j in range(ny) for i in range(nx)]
        self.c_right = [j * nu + i + 1 for j in range(ny) for i in range(nx)]
        self.c_bot = [j * nx + i for j in range(ny) for i in range(nx)]
        self.c_top = [(j + 1) * nx + i for j in range(ny) for i in range(nx)]

        # for each open u face: the four surrounding v faces (to average v)
        self.u_vnb = []
        for f in self.u_open:
            j, i = divmod(f, nu)
            self.u_vnb.append((j * nx + i - 1, j * nx + i,
                               (j + 1) * nx + i - 1, (j + 1) * nx + i))
        # for each open v face: the four surrounding u faces
        self.v_unb = []
        for f in self.v_open:
            j, i = divmod(f, nx)
            self.v_unb.append(((j - 1) * nu + i, (j - 1) * nu + i + 1,
                               j * nu + i, j * nu + i + 1))

        # neighbour lists for diffusion
        self.cell_nb = []
        for c in self.fluid_cells:
            j, i = divmod(c, nx)
            self.cell_nb.append(tuple(nj * nx + ni for ni, nj in
                                      ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                                      if fluid(ni, nj)))
        # flux-form dye stencils: (face, upwind-left cell, left, right,
        # downwind-right cell); missing/solid outer cells repeat the inner one
        def cell_or(i, j, fallback):
            return j * nx + i if fluid(i, j) else fallback
        self.u_flux = []
        for f in self.u_open:
            j, i = divmod(f, nu)
            L, R = j * nx + i - 1, j * nx + i
            self.u_flux.append((f, cell_or(i - 2, j, L), L, R, cell_or(i + 1, j, R)))
        self.v_flux = []
        for f in self.v_open:
            j, i = divmod(f, nx)
            B, T = (j - 1) * nx + i, j * nx + i
            self.v_flux.append((f, cell_or(i, j - 2, B), B, T, cell_or(i, j + 1, T)))

        u_open_set = set(self.u_open)
        self.u_nb = []
        for f in self.u_open:
            j, i = divmod(f, nu)
            self.u_nb.append(tuple(nj * nu + ni for ni, nj in
                                   ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                                   if 0 <= ni < nu and 0 <= nj < ny
                                   and (nj * nu + ni) in u_open_set))
        v_open_set = set(self.v_open)
        self.v_nb = []
        for f in self.v_open:
            j, i = divmod(f, nx)
            self.v_nb.append(tuple(nj * nx + ni for ni, nj in
                                   ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                                   if 0 <= ni < nx and 0 <= nj < ny + 1
                                   and (nj * nx + ni) in v_open_set))

        # Pressure matrix: diag = number of open faces, off-diag = -1.
        # Every connected fluid region has its own constant null space, so
        # one cell per region is pinned to zero pressure (an obstacle wall
        # that splits the box would otherwise leave the matrix singular).
        n = nx * ny
        self.pins = pins = self._region_pins()
        self.pin = pins[0] if pins else -1
        pinned = set(pins)
        rows = []
        for c in range(n):
            j, i = divmod(c, nx)
            row = {}
            if solid[c] or c in pinned:
                row[c] = 1.0
            else:
                cnt = 0
                for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if fluid(ni, nj):
                        cnt += 1
                        nc = nj * nx + ni
                        if nc < c and nc not in pinned:
                            row[nc] = -1.0
                row[c] = float(cnt) if cnt else 1.0
            rows.append(row)
        self._chol = BandedCholesky(n, nx, rows)
        self._zero_closed()

    def _region_pins(self):
        """Lowest-index cell of every 4-connected fluid region."""
        nx, ny, solid = self.nx, self.ny, self.solid
        seen = bytearray(nx * ny)
        pins = []
        for start in self.fluid_cells:
            if seen[start]:
                continue
            pins.append(start)
            seen[start] = 1
            stack = [start]
            while stack:
                c = stack.pop()
                j, i = divmod(c, nx)
                for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if 0 <= ni < nx and 0 <= nj < ny:
                        nc = nj * nx + ni
                        if not seen[nc] and not solid[nc]:
                            seen[nc] = 1
                            stack.append(nc)
        return pins

    def _zero_closed(self):
        uo = set(self.u_open)
        vo = set(self.v_open)
        self.u = [x if k in uo else 0.0 for k, x in enumerate(self.u)]
        self.v = [x if k in vo else 0.0 for k, x in enumerate(self.v)]
        self.dye = [0.0 if s else d for s, d in zip(self.solid, self.dye)]
        self.dye2 = [0.0 if s else d for s, d in zip(self.solid, self.dye2)]
        self.temperature = [0.0 if s else d for s, d in zip(self.solid, self.temperature)]

    # ------------------------------------------------------------ diagnostics
    def divergence(self):
        """Discrete divergence per cell (0 inside obstacles)."""
        u, v = self.u, self.v
        return [0.0 if s else (u[r] - u[l] + v[t] - v[b])
                for s, l, r, b, t in zip(self.solid, self.c_left, self.c_right,
                                         self.c_bot, self.c_top)]

    def max_divergence(self):
        return max(abs(d) for d in self.divergence())

    def dye_mass(self):
        return sum(self.dye)

    def dye2_mass(self):
        return sum(self.dye2)

    def cell_velocity(self, i, j):
        """Velocity interpolated to the centre of cell (i, j)."""
        c = j * self.nx + i
        return (0.5 * (self.u[self.c_left[c]] + self.u[self.c_right[c]]),
                0.5 * (self.v[self.c_bot[c]] + self.v[self.c_top[c]]))

    def kinetic_energy(self):
        return 0.5 * (sum(x * x for x in self.u) + sum(x * x for x in self.v))

    # ------------------------------------------------------------ state I/O
    _PARAMS = ("nx", "ny", "dt", "viscosity", "diffusion", "buoyancy", "dye_decay",
               "diffuse_iters", "conserve_dye", "dye_advection", "vorticity",
               "heat_buoyancy", "cooling")

    def state(self):
        """Everything needed to continue this simulation exactly, as plain
        JSON-ready data (floats survive a JSON round trip bit for bit)."""
        d = dict((k, getattr(self, k)) for k in self._PARAMS)
        d.update({"format": "spillway-state-1", "time": self.time, "steps": self.steps,
                  "solid": [1 if s else 0 for s in self.solid], "u": self.u, "v": self.v,
                  "dye": self.dye, "dye2": self.dye2 if self._dye2_used else None,
                  "temperature": self.temperature if self._heat_used else None})
        return d

    @classmethod
    def from_state(cls, d):
        """Rebuild a solver from :meth:`state` output."""
        if d.get("format") != "spillway-state-1":
            raise ValueError("not a spillway state (format %r)" % d.get("format"))
        kw = dict((k, d[k]) for k in cls._PARAMS if k in d)
        sim = cls(solid=d["solid"], **kw)
        n = sim.nx * sim.ny
        if (len(d["u"]), len(d["v"]), len(d["dye"])) != (len(sim.u), len(sim.v), n):
            raise ValueError("state arrays do not match a %dx%d grid" % (sim.nx, sim.ny))
        sim.u, sim.v, sim.dye = list(d["u"]), list(d["v"]), list(d["dye"])
        if d.get("dye2") is not None:
            sim.dye2 = list(d["dye2"])
            sim._dye2_used = True
        if d.get("temperature") is not None:
            sim.temperature = list(d["temperature"])
            sim._heat_used = True
        sim.time, sim.steps = d["time"], d["steps"]
        return sim

    def save_state(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.state(), fh, separators=(",", ":"))

    @classmethod
    def load_state(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls.from_state(json.load(fh))

    # ------------------------------------------------------------- operators
    def project(self):
        """Remove the divergent part of the velocity field (exact solve)."""
        div = self.divergence()
        rhs = [-d for d in div]
        for c in self.pins:
            rhs[c] = 0.0
        for c, s in enumerate(self.solid):
            if s:
                rhs[c] = 0.0
        p = self._chol.solve(rhs)
        nx, nu = self.nx, self.nx + 1
        u, v = self.u, self.v
        for f in self.u_open:
            j, i = divmod(f, nu)
            c = j * nx + i
            u[f] -= p[c] - p[c - 1]
        for f in self.v_open:
            c = f
            v[f] -= p[c] - p[c - nx]
        self.pressure = p
        return p

    def _diffuse(self, q, idx, nbs, a):
        if a <= 0.0:
            return
        q0 = [q[k] for k in idx]
        for _ in range(self.diffuse_iters):
            for k, (c, nb) in enumerate(zip(idx, nbs)):
                s = q0[k]
                for n_ in nb:
                    s += a * q[n_]
                q[c] = s / (1.0 + a * len(nb))

    def diffuse_velocity(self):
        a = self.viscosity * self.dt
        self._diffuse(self.u, self.u_open, self.u_nb, a)
        self._diffuse(self.v, self.v_open, self.v_nb, a)

    def diffuse_dye(self):
        a = self.diffusion * self.dt
        self._diffuse(self.dye, self.fluid_cells, self.cell_nb, a)
        if self._dye2_used:
            self._diffuse(self.dye2, self.fluid_cells, self.cell_nb, a)
        if self._heat_used:
            self._diffuse(self.temperature, self.fluid_cells, self.cell_nb, a)

    @staticmethod
    def _sample(q, w, hgt, ox, oy, x, y):
        fx = x - ox
        fy = y - oy
        if fx < 0.0:
            fx = 0.0
        elif fx > w - 1.001:
            fx = w - 1.001
        if fy < 0.0:
            fy = 0.0
        elif fy > hgt - 1.001:
            fy = hgt - 1.001
        i0 = int(fx)
        j0 = int(fy)
        sx = fx - i0
        sy = fy - j0
        k = j0 * w + i0
        return ((1.0 - sy) * ((1.0 - sx) * q[k] + sx * q[k + 1])
                + sy * ((1.0 - sx) * q[k + w] + sx * q[k + w + 1]))

    def _backtrace(self, x, y, uu, vv):
        """Midpoint (RK2) backtrace from (x, y) with local velocity (uu, vv).

        A first-order (Euler) backtrace spirals outward in rotating flow and
        steadily bleeds dye out of vortices; the midpoint rule removes most of
        that bias.
        """
        nx, ny, dt = self.nx, self.ny, self.dt
        sample = self._sample
        xm = min(max(x - 0.5 * dt * uu, 0.5), nx - 0.5)
        ym = min(max(y - 0.5 * dt * vv, 0.5), ny - 0.5)
        um = sample(self._u_src, nx + 1, ny, 0.0, 0.5, xm, ym)
        vm = sample(self._v_src, nx, ny + 1, 0.5, 0.0, xm, ym)
        return (min(max(x - dt * um, 0.5), nx - 0.5),
                min(max(y - dt * vm, 0.5), ny - 0.5))

    def advect_velocity(self):
        nx, ny = self.nx, self.ny
        nu = nx + 1
        u0, v0 = self.u, self.v
        self._u_src, self._v_src = u0, v0
        u1 = list(u0)
        v1 = list(v0)
        sample = self._sample
        back = self._backtrace
        for f, (a, b, c, d) in zip(self.u_open, self.u_vnb):
            j, i = divmod(f, nu)
            x, y = back(i, j + 0.5, u0[f], 0.25 * (v0[a] + v0[b] + v0[c] + v0[d]))
            u1[f] = sample(u0, nu, ny, 0.0, 0.5, x, y)
        for f, (a, b, c, d) in zip(self.v_open, self.v_unb):
            j, i = divmod(f, nx)
            x, y = back(i + 0.5, j, 0.25 * (u0[a] + u0[b] + u0[c] + u0[d]), v0[f])
            v1[f] = sample(v0, nx, ny + 1, 0.5, 0.0, x, y)
        self.u, self.v = u1, v1

    def advect_dye(self):
        if self.dye_advection == "flux":
            self.advect_dye_flux()
        else:
            self.advect_dye_semi_lagrangian()
        if self.dye_decay > 0.0:
            k = max(0.0, 1.0 - self.dye_decay * self.dt)
            self.dye = [x * k for x in self.dye]
            if self._dye2_used:
                self.dye2 = [x * k for x in self.dye2]
        if self._heat_used and self.cooling > 0.0:
            # Newtonian cooling toward the ambient (zero excess temperature)
            k = math.exp(-self.cooling * self.dt)
            self.temperature = [x * k for x in self.temperature]

    def advect_dye_flux(self, max_courant=0.5):
        """Conservative finite-volume dye transport (MUSCL, minmod limiter).

        Dye moves only as fluxes through open faces, so whatever leaves one
        cell enters its neighbour: total mass is conserved to round-off with
        no global correction, and nothing ever leaks into obstacles or
        walls.  The step is sub-cycled so that no cell's outgoing Courant
        numbers sum to more than ``max_courant``, which keeps the limited
        scheme free of negative dye.
        """
        u, v, dt = self.u, self.v, self.dt
        cl, cr, cb, ct = self.c_left, self.c_right, self.c_bot, self.c_top
        worst = 0.0
        for c in self.fluid_cells:
            out = (max(0.0, -u[cl[c]]) + max(0.0, u[cr[c]])
                   + max(0.0, -v[cb[c]]) + max(0.0, v[ct[c]]))
            if out > worst:
                worst = out
        sub = max(1, int(math.ceil(worst * dt / max_courant - 1e-12)))
        self.last_dye_substeps = sub
        self.dye = self._flux_transport(self.dye, sub, dt / sub)
        if self._dye2_used:
            self.dye2 = self._flux_transport(self.dye2, sub, dt / sub)
        if self._heat_used:
            self.temperature = self._flux_transport(self.temperature, sub, dt / sub)

    def _flux_transport(self, q, sub, h):
        u, v = self.u, self.v
        for _ in range(sub):
            q = list(q)
            src = list(q)
            for vel, stencils in ((u, self.u_flux), (v, self.v_flux)):
                for f, a, L, R, b in stencils:
                    w = vel[f]
                    if w == 0.0:
                        continue
                    c = w * h
                    if w > 0.0:
                        qc = src[L]
                        d1, d2 = qc - src[a], src[R] - qc
                        frac = 1.0 - c
                    else:
                        qc = src[R]
                        d1, d2 = src[b] - qc, qc - src[L]
                        frac = 1.0 + c
                    # minmod slope
                    if d1 * d2 > 0.0:
                        slope = d1 if abs(d1) < abs(d2) else d2
                        qc += (0.5 * frac * slope) if w > 0.0 else (-0.5 * frac * slope)
                    flux = c * qc
                    q[L] -= flux
                    q[R] += flux
        return q

    def advect_dye_semi_lagrangian(self):
        self.dye = self._sl_transport(self.dye)
        if self._dye2_used:
            self.dye2 = self._sl_transport(self.dye2)
        if self._heat_used:
            self.temperature = self._sl_transport(self.temperature)

    def _sl_transport(self, q0):
        nx, ny = self.nx, self.ny
        u, v = self.u, self.v
        self._u_src, self._v_src = u, v
        q1 = [0.0] * (nx * ny)
        sample = self._sample
        back = self._backtrace
        cl, cr, cb, ct = self.c_left, self.c_right, self.c_bot, self.c_top
        for c in self.fluid_cells:
            j, i = divmod(c, nx)
            x, y = back(i + 0.5, j + 0.5, 0.5 * (u[cl[c]] + u[cr[c]]),
                        0.5 * (v[cb[c]] + v[ct[c]]))
            q1[c] = sample(q0, nx, ny, 0.5, 0.5, x, y)
        if self.conserve_dye:
            # Semi-Lagrangian advection is not conservative: in sheared,
            # swirling flow the interpolation error has a consistent sign and
            # slowly bleeds dye (a few percent per second of strong swirl).
            # A global mass fixer, as used in semi-Lagrangian weather models,
            # rescales the advected field back to its pre-advection mass.
            before = sum(q0)
            after = sum(q1)
            if after > 1e-12 and before > 0.0:
                k = before / after
                q1 = [x * k for x in q1]
        return q1

    def curl(self):
        """Vorticity dv/dx - du/dy at every cell centre (0 in obstacles)."""
        nx, ny = self.nx, self.ny
        vel = [self.cell_velocity(c % nx, c // nx) for c in range(nx * ny)]
        solid = self.solid
        w = [0.0] * (nx * ny)
        for c in self.fluid_cells:
            j, i = divmod(c, nx)
            l = c - 1 if i > 0 and not solid[c - 1] else c
            r = c + 1 if i < nx - 1 and not solid[c + 1] else c
            b = c - nx if j > 0 and not solid[c - nx] else c
            t = c + nx if j < ny - 1 and not solid[c + nx] else c
            dx = (r % nx) - (l % nx) or 1
            dy = (t // nx) - (b // nx) or 1
            w[c] = (vel[r][1] - vel[l][1]) / dx - (vel[t][0] - vel[b][0]) / dy
        return w

    def apply_vorticity_confinement(self):
        """Fedkiw-style confinement: push along N x omega, where N points up
        the gradient of |omega|, to re-energise eddies that numerical
        dissipation smears out.  Applied before projection, so the stored
        field stays divergence free."""
        eps = self.vorticity
        if eps <= 0.0:
            return
        nx, ny, dt, solid = self.nx, self.ny, self.dt, self.solid
        w = self.curl()
        aw = [abs(x) for x in w]
        fx = [0.0] * (nx * ny)
        fy = [0.0] * (nx * ny)
        for c in self.fluid_cells:
            j, i = divmod(c, nx)
            if i == 0 or i == nx - 1 or j == 0 or j == ny - 1:
                continue
            gx = 0.5 * (aw[c + 1] - aw[c - 1])
            gy = 0.5 * (aw[c + nx] - aw[c - nx])
            g = math.sqrt(gx * gx + gy * gy)
            if g < 1e-10:
                continue
            fx[c] = eps * (gy / g) * w[c]
            fy[c] = -eps * (gx / g) * w[c]
        nu = nx + 1
        u, v = self.u, self.v
        for f in self.u_open:
            j, i = divmod(f, nu)
            c = j * nx + i
            u[f] += dt * 0.5 * (fx[c - 1] + fx[c])
        for f in self.v_open:
            v[f] += dt * 0.5 * (fy[f - nx] + fy[f])

    def apply_buoyancy(self):
        nx, v = self.nx, self.v
        if self.buoyancy != 0.0:
            k = self.buoyancy * self.dt * 0.5
            dye = self.dye
            if self._dye2_used:
                dye = [a + b for a, b in zip(dye, self.dye2)]
            for f in self.v_open:
                v[f] += k * (dye[f] + dye[f - nx])
        if self._heat_used and self.heat_buoyancy != 0.0:
            k = self.heat_buoyancy * self.dt * 0.5
            t = self.temperature
            for f in self.v_open:
                v[f] += k * (t[f] + t[f - nx])

    # ------------------------------------------------------------ sources
    def add_dye(self, ci, cj, radius, amount, channel=0):
        """Add dye in a disc; ``channel`` 1 is the second dye colour."""
        if channel not in (0, 1):
            raise ValueError("dye channel must be 0 or 1")
        if channel == 1:
            self._dye2_used = True
        field = self.dye2 if channel else self.dye
        nx, ny = self.nx, self.ny
        r2 = radius * radius
        for j in range(max(0, int(cj - radius) - 1), min(ny, int(cj + radius) + 2)):
            for i in range(max(0, int(ci - radius) - 1), min(nx, int(ci + radius) + 2)):
                dx, dy = i + 0.5 - ci, j + 0.5 - cj
                c = j * nx + i
                if dx * dx + dy * dy <= r2 and not self.solid[c]:
                    field[c] += amount

    def add_heat(self, ci, cj, radius, amount):
        """Raise the excess temperature in a disc; hot fluid rises with
        ``heat_buoyancy`` and cools at rate ``cooling`` (1/s)."""
        self._heat_used = True
        nx, ny, t = self.nx, self.ny, self.temperature
        r2 = radius * radius
        for j in range(max(0, int(cj - radius) - 1), min(ny, int(cj + radius) + 2)):
            for i in range(max(0, int(ci - radius) - 1), min(nx, int(ci + radius) + 2)):
                dx, dy = i + 0.5 - ci, j + 0.5 - cj
                c = j * nx + i
                if dx * dx + dy * dy <= r2 and not self.solid[c]:
                    t[c] += amount

    def heat_content(self):
        return sum(self.temperature)

    def add_velocity(self, ci, cj, radius, vx, vy):
        """Set velocity in a disc (centre in grid units) to (vx, vy)."""
        nx, ny = self.nx, self.ny
        nu = nx + 1
        r2 = radius * radius
        uo = set(self.u_open)
        vo = set(self.v_open)
        for j in range(max(0, int(cj - radius) - 1), min(ny, int(cj + radius) + 2)):
            for i in range(max(0, int(ci - radius) - 1), min(nu, int(ci + radius) + 2)):
                dx, dy = i - ci, j + 0.5 - cj
                f = j * nu + i
                if dx * dx + dy * dy <= r2 and f in uo:
                    self.u[f] = vx
        for j in range(max(0, int(cj - radius) - 1), min(ny + 1, int(cj + radius) + 2)):
            for i in range(max(0, int(ci - radius) - 1), min(nx, int(ci + radius) + 2)):
                dx, dy = i + 0.5 - ci, j - cj
                f = j * nx + i
                if dx * dx + dy * dy <= r2 and f in vo:
                    self.v[f] = vy

    # --------------------------------------------------------------- step
    def step(self):
        self.apply_buoyancy()
        self.apply_vorticity_confinement()
        self.diffuse_velocity()
        self.project()
        self.advect_velocity()
        self.project()
        self.diffuse_dye()
        self.advect_dye()
        self.time += self.dt
        self.steps += 1
