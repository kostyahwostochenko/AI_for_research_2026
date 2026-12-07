"""Three-grid Hopf search for H2/O2/N2 burner flames."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import cantera as ct
import numpy as np
from threadpoolctl import threadpool_limits

from crossing import crossing, richardson
from hopf_solver import Stability, spectrum
from settings import Conditions, MECH, ROOT, adiabatic, parameters


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def discover(args, grid, seed, conditions, limits, shifts, trail, checkpoint):
    """March down from a stable flame. Locate the first sampled loss of stability."""
    low, high = limits
    st = Stability(
        args.model,
        args.phi,
        2,
        high,
        L=args.length,
        grid=grid,
        conditions=conditions,
        mechanism=MECH,
        seed=seed,
    )

    def probe(m):
        J, M = st.pencil(m)
        modes = []
        counts = []
        for hz in shifts:
            batch = spectrum(
                J,
                M,
                [hz],
                count=4,
                real_shift=max(1.0, 0.02 * 2 * np.pi * hz),
                audit=True,
            )
            counts.append(len(batch))
            modes.extend(batch)
        if not counts[0] or not any(counts[1:]):
            raise RuntimeError(f"Insufficient spectral coverage at m={m:g}")
        z, error, _ = max(modes, key=lambda entry: entry[0].real)
        hz = abs(z.imag) / (2 * np.pi)
        trail.append(
            dict(
                nodes=len(grid),
                m=m,
                growth=z.real,
                Hz=hz,
                residual=error,
                counts=counts,
            )
        )
        checkpoint()
        print(
            f"scan N={len(grid)} m={m:.7g} growth={z.real:.7g} Hz={hz:.7g}", flush=True
        )
        return z.real, hz

    previous = None
    for m in np.geomspace(high, low, args.mass_steps):
        growth, hz = probe(m)
        if growth >= 0:
            if previous is None:
                raise RuntimeError(
                    "Upper mass endpoint already unstable; change --mass-range"
                )
            lo, hi = m, previous
            # Shorten the bracket so the same oscillatory mode can be followed locally.
            while hi / lo > 1.012:
                mid = (lo + hi) / 2
                test, f = probe(mid)
                if test >= 0:
                    lo, hz = mid, f
                else:
                    hi = mid
            if not args.freq_range[0] <= hz <= args.freq_range[1]:
                raise RuntimeError(
                    f"Leading sampled crossing at {hz:g} Hz is real or outside --freq-range"
                )
            return (lo + hi) / 2, hz, (lo, hi), st.f
        previous = m
    raise RuntimeError(
        "No sampled loss of stability within mass and frequency search window"
    )


def hints(model, phi, nodes):
    with (ROOT / "reference_data/grids.csv").open(encoding="utf-8-sig") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["model"] == model
            and int(r["nodes"]) == nodes
            and np.isclose(float(r["phi"]), phi, rtol=0, atol=1e-10)
        ]
    return [float(rows[0][key]) for key in ("mc", "Hz")] if rows else (None, None)


def run(args):
    t = time.perf_counter()
    conditions = Conditions(args.temperature, args.pressure, args.n2_o2)
    folder = args.out / (
        f"{Path(args.model).stem}_phi{args.phi:g}_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    folder.mkdir(parents=True)
    path = folder / "result.json"
    result = dict(
        status="running",
        phi=args.phi,
        model=args.model,
        conditions=asdict(conditions),
        mechanism_sha256=hashlib.sha256(Path(MECH).read_bytes()).hexdigest(),
        cantera=ct.__version__,
        settings={k: v for k, v in vars(args).items() if k != "out"},
        grids=[],
        scan=[],
    )

    def save():
        result["seconds"] = time.perf_counter() - t
        write_json(path, result)

    print(path.resolve(), flush=True)
    try:
        result["mask"] = parameters(args.model)
        save()
        mad, mad_coarse = adiabatic(args.model, args.phi, MECH, conditions)
        result.update(m_ad=mad, m_ad_coarse=mad_coarse)
        bounds = args.mass_range or [r * mad for r in args.mass_fraction]
        shifts = np.r_[0.0, np.geomspace(*args.freq_range, args.shifts)]
        result.update(mass_bounds=bounds, scan_shifts_hz=list(shifts))
        edges = [0.0, 0.0016, 0.004, args.length]
        counts = [267, 80, 100 * (args.length - 0.004) / 0.012]
        grid = np.r_[
            np.concatenate(
                [
                    np.linspace(
                        a, b, max(4, round(n * args.grid_scale)), endpoint=False
                    )
                    for a, b, n in zip(edges, edges[1:], counts)
                ]
            ),
            args.length,
        ]
        seed = None
        for level in range(3):
            bracket = None
            known_m, known_f = (None, None)
            if args.search == "local" and (args.guess is None or args.hz is None):
                known_m, known_f = hints(args.model, args.phi, len(grid))
            if level and (
                args.search == "scan" or args.guess or args.hz or known_m is None
            ):
                guess, hz = point["mc"], point["Hz"]
            else:
                guess, hz = args.guess or known_m, args.hz or known_f

            def scan():
                return discover(
                    args, grid, seed, conditions, bounds, shifts, result["scan"], save
                )

            if args.search == "scan" and level == 0:
                guess, hz, bracket, seed = scan()
            if guess is None or hz is None:
                raise ValueError(
                    "For this local search supply --guess and --hz, or use --search scan"
                )
            # The first grid performs the full scan. Subsequent grids continue the branch.
            kwargs = dict(
                conditions=conditions,
                mass_bounds=bounds if args.search == "scan" else None,
                freq_bounds=args.freq_range if args.search == "scan" else None,
                audit_shifts=(
                    shifts.tolist() if args.search == "scan" and level == 2 else []
                ),
            )
            try:
                point, flame = crossing(
                    args.model,
                    args.phi,
                    grid,
                    guess,
                    hz,
                    MECH,
                    seed,
                    level == 2,
                    bracket=bracket,
                    **kwargs,
                )
            except (RuntimeError, ct.CanteraError) as e:
                if args.search != "scan" or level == 0:
                    raise
                result.setdefault("rescans", []).append(
                    dict(nodes=len(grid), reason=str(e))
                )
                guess, hz, bracket, scan_flame = scan()
                point, flame = crossing(
                    args.model,
                    args.phi,
                    grid,
                    guess,
                    hz,
                    MECH,
                    scan_flame,
                    level == 2,
                    bracket=bracket,
                    **kwargs,
                )
            result["grids"].append(point)
            seed = flame
            save()
            print(
                f"N={len(grid)} mc={point['mc']:.8g} f={point['Hz']:.8g} Hz", flush=True
            )
            grid = np.sort(np.r_[grid, (grid[1:] + grid[:-1]) / 2])
        for key in ("mc", "Hz"):
            result[key] = richardson([g[key] for g in result["grids"]])
        if result["mc"]["limit"] is None or result["Hz"]["limit"] is None:
            result["status"] = "grid_limit_unresolved"
        else:
            result.update(status="complete", mc_over_m_ad=result["mc"]["limit"] / mad)
        print(result["status"], "mc:", result["mc"], "Hz:", result["Hz"])
        save()
    except Exception as e:
        result.update(status="failed", error=str(e))
        save()
        raise
    return result["status"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "--model", default="full", help="full, both23, forwardII or JSON path"
    )
    p.add_argument("--phi", type=float, required=True)
    p.add_argument(
        "--temperature",
        type=float,
        default=298.0,
        help="inlet and burner temperature, K",
    )
    p.add_argument("--pressure", type=float, default=101325.0, help="pressure, Pa")
    p.add_argument("--n2-o2", type=float, default=3.76, help="molar N2/O2 in oxidizer")
    p.add_argument(
        "--length", type=float, default=0.016, help="burner domain length, m"
    )
    p.add_argument(
        "--grid-scale",
        type=float,
        default=1.0,
        help="multiplier for initial interval counts",
    )
    p.add_argument("--search", choices=("scan", "local"), default="scan")
    mass = p.add_mutually_exclusive_group()
    mass.add_argument(
        "--mass-range",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        help="absolute mass flux, kg/(m2 s)",
    )
    mass.add_argument(
        "--mass-fraction",
        type=float,
        nargs=2,
        default=[0.003, 0.80],
        metavar=("LOW", "HIGH"),
        help="fractions of own m_ad",
    )
    p.add_argument(
        "--mass-steps", type=int, default=20, help="log-spaced mass samples in scan"
    )
    p.add_argument(
        "--freq-range",
        type=float,
        nargs=2,
        default=[5.0, 16000.0],
        metavar=("LOW", "HIGH"),
        help="scan frequencies, Hz",
    )
    p.add_argument(
        "--shifts", type=int, default=13, help="number of log-spaced positive shifts"
    )
    p.add_argument("--guess", type=float, help="local initial mass flux")
    p.add_argument("--hz", type=float, help="local initial frequency, Hz")
    p.add_argument("--out", type=Path, default=Path("runs"))
    a = p.parse_args()
    nums = [
        a.phi,
        a.temperature,
        a.pressure,
        a.n2_o2,
        a.length,
        a.grid_scale,
        *a.freq_range,
        *(a.mass_range or a.mass_fraction),
    ]
    nums += [v for v in (a.guess, a.hz) if v is not None]
    if not np.isfinite(nums).all() or min(nums) <= 0 or a.length <= 0.004:
        p.error("Expected positive finite inputs and length > 0.004 m")
    for lo, hi in (a.freq_range, a.mass_range or a.mass_fraction):
        if lo >= hi:
            p.error("LOW must be below HIGH")
    if a.shifts < 2 or a.mass_steps < 2 or a.freq_range[1] >= 2e6 / (2 * np.pi):
        p.error(
            "Need at least two shifts and two mass samples; upper frequency must be below 318309 Hz"
        )
    if a.search == "scan" and (a.guess or a.hz):
        p.error("--guess and --hz are local-search options")
    with threadpool_limits(1):
        raise SystemExit(0 if run(a) == "complete" else 2)
