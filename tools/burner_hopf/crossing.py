"""Recompute burner Hopf thresholds on three nested grids (SI units)."""

import time

import numpy as np

from hopf_solver import Stability, spectrum


def crossing(
    model,
    phi,
    grid,
    guess,
    hz,
    mechanism,
    seed,
    broad,
    conditions,
    bracket=None,
    audit_shifts=(),
    mass_bounds=None,
    freq_bounds=None,
):
    start = time.perf_counter()
    st = Stability(
        model,
        phi,
        2,
        guess,
        freq=hz,
        mechanism=mechanism,
        grid=grid,
        seed=seed,
        conditions=conditions,
        L=grid[-1],
    )
    samples = []

    def evaluate(m):
        J, M = st.pencil(m)
        modes = spectrum(
            J, M, [hz], count=1, real_shift=min(50.0, 0.04 * 2 * np.pi * hz), audit=True
        )
        if not modes:
            raise RuntimeError(f"No verified eigenvalue at {m}")
        z, err, v = min(modes, key=lambda s: abs(s[0] - 2j * np.pi * hz))
        if abs(z.imag / (2 * np.pi * hz) - 1) > 0.4:
            raise RuntimeError("Lost the oscillatory mode")
        samples.append(dict(m=m, growth=z.real, Hz=z.imag / (2 * np.pi), residual=err))
        return z.real, v, J, M

    intervals = ([bracket] if bracket else []) + [
        (guess * (1 - d), guess * (1 + d)) for d in (0.003, 0.012, 0.05, 0.15, 0.35)
    ]
    for lo, hi in intervals:
        if mass_bounds is not None:
            lo, hi = max(lo, mass_bounds[0]), min(hi, mass_bounds[1])
            if lo >= hi:
                continue
        a, va, _, _ = evaluate(lo)
        b, vb, _, _ = evaluate(hi)
        if a > 0 > b:
            break
    else:
        raise RuntimeError("Could not bracket the crossing")
    endpoints = samples[-2:].copy()
    mac = abs(np.vdot(va, vb)) ** 2 / (np.vdot(va, va).real * np.vdot(vb, vb).real)
    if mac < 0.9:
        raise RuntimeError(f"Endpoint mode mismatch: {mac}")
    for _ in range(20):
        m = lo + (hi - lo) * a / (a - b)
        growth, v, J, M = evaluate(m)
        if abs(growth) < 0.0005:
            break
        if growth > 0:
            lo, a = m, growth
        else:
            hi, b = m, growth
    else:
        raise RuntimeError("Unresolved crossing")
    root = samples[-1]
    if freq_bounds is not None and not freq_bounds[0] <= root["Hz"] <= freq_bounds[1]:
        raise RuntimeError("Refined crossing outside the specified frequency range")
    audit = []
    if broad:
        for factor in sorted(
            set(
                [0.0, 0.4, 0.7, 1.0, 1.45, 2.1, 3.2, 5.0]
                + [f / root["Hz"] for f in audit_shifts]
            )
        ):
            modes = spectrum(
                J,
                M,
                [factor * root["Hz"]],
                count=4,
                real_shift=0.04 * 2 * np.pi * root["Hz"],
                audit=True,
            )
            audit.append(
                dict(
                    factor=factor,
                    modes=[[z.real, z.imag / (2 * np.pi), e] for z, e, _ in modes],
                )
            )
        other = [
            a
            for entry in audit
            for a, f, _ in entry["modes"]
            if abs(abs(f) - root["Hz"]) > root["Hz"] * 0.001 or abs(a - growth) > 1
        ]
        if (
            not audit[0]["modes"]
            or not next(entry["modes"] for entry in audit if entry["factor"] == 1.0)
            or not other
            or max(other) > 0.001
        ):
            raise RuntimeError(
                "Failed to confirm the leading mode in the sampled spectrum"
            )
    return (
        dict(
            mc=m,
            Hz=root["Hz"],
            re=growth,
            residual=root["residual"],
            nodes=len(grid),
            samples=samples,
            endpoints=endpoints,
            overlap=mac,
            tangent=st.tangent_checks,
            audit=audit,
            pencils=len(samples),
            burner_solves=len(samples) + st.warm_solves,
            warm_solves=st.warm_solves,
            seconds=time.perf_counter() - start,
        ),
        st.f,
    )


def richardson(values):
    coarse, medium, fine = values
    first, last = medium - coarse, fine - medium
    if last == 0 or first / last <= 1:
        return dict(p=None, limit=None)
    ratio = first / last
    limit = fine + last / (ratio - 1)
    if not np.isfinite(limit) or limit <= 0:
        return dict(p=np.log2(ratio), limit=None)
    return dict(p=np.log2(ratio), limit=limit)
