"""Physical stability of the Cantera 3.2 stationary isobaric burner, SI units."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, eigs, LinearOperator, ArpackNoConvergence

import cantera as ct
from settings import MECH, Conditions, make_gas


def mesh(level, L):
    edges = [0.0, 0.0016, 0.004, L]
    return np.r_[
        np.concatenate(
            [
                np.linspace(a, b, max(4, round((b - a) / h * level)), endpoint=False)
                for a, b, h in zip(edges, edges[1:], [12e-6, 60e-6, 240e-6])
            ]
        ),
        L,
    ]


def spectrum(J, M, shifts_hz, count=8, real_shift=0.0, audit=False):
    """Finite eigenvalues near each specified shift, with direct pencil residuals."""
    found = []
    for freq in shifts_hz:
        s = complex(real_shift, 2 * np.pi * freq)
        lu = splu((J - s * M).tocsc())
        op = LinearOperator(J.shape, dtype=complex, matvec=lambda v: lu.solve(M @ v))
        initial = np.random.default_rng(71).normal(size=J.shape[0])
        try:
            mu, vec = eigs(
                op, k=count, ncv=28, tol=1e-9, maxiter=8 if audit else 180, v0=initial
            )
        except ArpackNoConvergence as exc:
            if len(exc.eigenvalues) >= (1 if audit else 2):
                mu, vec = exc.eigenvalues, exc.eigenvectors
            elif audit:
                try:
                    mu, vec = eigs(op, k=1, ncv=40, tol=1e-7, maxiter=24, v0=initial)
                except ArpackNoConvergence:
                    continue
            else:
                mu, vec = eigs(op, k=count, ncv=48, tol=1e-8, maxiter=450, v0=initial)
        for z, v in zip(s + 1 / mu, vec.T):
            if abs(z) > 2e6:
                continue
            jv = J @ v
            mv = M @ v
            err = np.linalg.norm(jv - z * mv) / (
                np.linalg.norm(jv) + abs(z) * np.linalg.norm(mv)
            )
            if err < 1e-5:
                found.append((z, err, v))
    return found


class Stability:
    def __init__(
        self,
        model,
        phi,
        level,
        m,
        L=0.016,
        fd=1.0,
        freq=2500,
        *,
        mechanism=MECH,
        grid=None,
        seed=None,
        conditions=Conditions(),
    ):
        g = make_gas(model, phi, mechanism, conditions)
        f = self.f = ct.BurnerFlame(g, grid=mesh(level, L) if grid is None else grid)
        f.burner.mdot = m
        f.set_initial_guess()
        x = f.grid
        # Start the heating layer near the surface, retaining physical inlet flux BCs.
        yy = f.Y
        tt = f.T
        uu = f.velocity
        mix = np.tanh(x / 0.00028) ** 1.8
        for k, p in [("T", tt), ("velocity", uu), *zip(g.species_names, yy)]:
            f.flame.set_values(k, p[0] + (p[-1] - p[0]) * mix)
        f.flame.set_steady_tolerances(default=(2e-8, 1e-13), H=(1e-7, 1e-19))
        f.set_max_grid_points(f.flame, 10000)
        warm = seed
        self.warm_solves = 0
        if level > 1 and warm is None:
            warm = Stability(
                model,
                phi,
                1.0,
                m,
                L,
                fd,
                freq,
                mechanism=mechanism,
                conditions=conditions,
            ).f
            warm.solve(loglevel=0, refine_grid=False)
            self.warm_solves = 1
        if warm is not None:
            for name in ["velocity", "T", *g.species_names]:
                dvals = np.interp(x, warm.grid, warm.flame.values(name))
                f.flame.set_values(name, dvals)
        self.names = ["velocity", "T"] + [s for s in g.species_names if s != "N2"]
        self.fd = fd
        self.freq = freq
        self.hist = []
        self.saved = {}
        self.pencils = {}
        self.tangent_checks = None
        self.scale = np.ones(len(self.names))
        self.scale[:2] = [2.0, 2000.0]
        for j, k in enumerate(self.names[2:], 2):
            self.scale[j] = 0.001 if k in ["H", "OH", "O", "HO2", "H2O2"] else 0.1

    def pencil(self, m):
        f = self.f
        d = f.flame
        if self.saved:
            q = min(self.saved, key=lambda k: abs(k - m))
            f.from_array(self.saved[q])
        f.burner.mdot = m
        f.solve(loglevel=0, refine_grid=False)
        if max(f.T) - f.burner.T < 50:
            raise RuntimeError("Extinguished branch")
        self.saved[m] = f.to_array()
        x = f.grid
        n = len(x)
        k = len(self.names)
        ids = np.arange(n * k).reshape(n, k)
        y = np.array([d.values(c) for c in self.names]).T.copy()
        bath = d.values("N2").copy()

        def residual():
            f.eval(0)
            return np.array([d.residuals(c) for c in self.names]).T.copy()

        # 3-color by node. The compensating inert fraction keeps sum(Y)=1.
        rows = []
        cols = []
        vals = []
        for j, name in enumerate(self.names):
            h = self.fd * (2e-6 * abs(y[:, j]) + [1e-7, 1e-4, 1e-12][min(j, 2)])
            for offset in range(3):
                ix = np.arange(offset, n, 3)
                delta = np.zeros(n)
                delta[ix] = h[ix]
                for sign in [1, -1]:
                    d.set_values(name, y[:, j] + sign * delta)
                    if j >= 2:
                        d.set_values("N2", bath - sign * delta)
                    if sign == 1:
                        a = residual()
                    else:
                        b = residual()
                d.set_values(name, y[:, j])
                if j >= 2:
                    d.set_values("N2", bath)
                diff = a - b
                for step in [-1, 0, 1]:
                    ii = ix[(ix + step >= 0) & (ix + step < n)]
                    rows.append(ids[ii + step].ravel())
                    cols.append(np.repeat(ids[ii, j], k))
                    vals.append((diff[ii + step] / (2 * h[ii, None])).ravel())
        residual()
        J = sparse.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n * k, n * k),
        ).tocsr()
        J.eliminate_zeros()
        M = sparse.lil_matrix(J.shape)
        interior = ids[1:-1, 1:].ravel()
        M[interior, interior] = 1.0
        rho = f.density
        w = f.mean_molecular_weight
        weights = dict(zip(f.gas.species_names, f.gas.molecular_weights))
        drho = np.column_stack(
            [
                -rho / f.T,
                *[
                    -rho * w * (1 / weights[s] - 1 / weights["N2"])
                    for s in self.names[2:]
                ],
            ]
        )
        cont = J[ids[:, 0]][:, ids[:, 0]].tocsr()
        intervals = 0
        for i in range(n):
            col = cont.indices[cont.indptr[i] : cont.indptr[i + 1]]
            if len(col) == 1:
                continue
            a, b = sorted(col)
            weight = cont[i, a] / rho[a]
            assert b == a + 1 and np.isclose(weight, -cont[i, b] / rho[b], rtol=1e-5)
            for q in (a, b):
                M[ids[i, 0], ids[q, 1:]] = weight * (x[b] - x[a]) * 0.5 * drho[q]
            intervals += 1
        assert intervals == n - 1
        if self.tangent_checks is None:
            rng = np.random.default_rng(13)
            step = rng.uniform(-1, 1, size=y.shape) * np.maximum(abs(y), 1e-15) * 1e-6
            # Independent simultaneous directional difference for all variables.
            F = []
            densities = []
            for sign in [1, -1]:
                for j, name in enumerate(self.names):
                    d.set_values(name, y[:, j] + sign * step[:, j])
                d.set_values("N2", bath - sign * step[:, 2:].sum(axis=1))
                F.append(residual())
                densities.append(f.density.copy())
            for j, name in enumerate(self.names):
                d.set_values(name, y[:, j])
            d.set_values("N2", bath)
            residual()
            actual = (F[0] - F[1]) / 2
            expected = (J @ step.ravel()).reshape(n, k)
            je = np.linalg.norm(actual - expected, axis=0) / np.maximum(
                np.linalg.norm(actual, axis=0), 1e-30
            )
            de = np.linalg.norm(
                (densities[0] - densities[1]) / 2 - (drho * step[:, 1:]).sum(axis=1)
            ) / np.linalg.norm((densities[0] - densities[1]) / 2)
            self.tangent_checks = dict(
                jacobian_by_field=dict(zip(self.names, je)), density=de
            )
            if max(je) > 1e-3 or de > 1e-5:
                raise RuntimeError(f"Tangent check failed {self.tangent_checks}")
        # Change variable scales and equilibrate algebraic/differential rows.
        D = sparse.diags(np.tile(self.scale, n))
        J = (J @ D).tocsc()
        M = (M.tocsc() @ D).tocsc()
        left = sparse.diags(1 / np.maximum(abs(J).max(axis=1).toarray().ravel(), 1e-30))
        return (left @ J).tocsc(), (left @ M).tocsc()
