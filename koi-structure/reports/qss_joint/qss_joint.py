"""Reconstruct O, OH and HO2 on saved Warnatz solutions without solving flames."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import cantera as ct
import matplotlib
import numpy as np
import scipy
from scipy.optimize import least_squares

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SERIES = HERE.parent / "qss_series"
sys.path.insert(0, str(SERIES))
import qss_series as series

control = series.control
RADICALS = control.RADICALS
PILOTS = (0.7, 2.0)
ROOT_ABS_PEAK = 1e-14
ROOT_COMPARE_RTOL = 1e-7


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def record(checks, label, calculated, reference, scale, **kwargs):
    result = control.check_close(calculated, reference, scale, label, **kwargs)
    stats = checks.setdefault(label, {})
    for key, value in result.items():
        stats[key] = max(stats.get(key, 0), value)


class Chemistry:
    def __init__(self, mechanism, legacy):
        self.gas = ct.Solution(str(mechanism))
        self.kinetics = control.audit(self.gas, legacy)
        reactants, products, self.nu, efficiency, third_body, _ = self.kinetics
        self.orders = np.concatenate((reactants, products))
        self.direction_nu = np.concatenate((self.nu, -self.nu), axis=1)
        self.efficiency = np.tile(efficiency, (2, 1))
        self.third_body = np.tile(third_body, 2)
        self.ids = [self.gas.species_index(s) for s in RADICALS]
        self.background = np.array([i for i in range(self.gas.n_species) if i not in self.ids])
        self.weights = {e: np.array([self.gas.n_atoms(s, e) for s in self.gas.species_names])
                        for e in self.gas.element_names}
        self.weights["mass"] = self.gas.molecular_weights
        self.checks = {}

    def verify_sources(self, rates, direct):
        terms = self.direction_nu * rates
        p, c, activity = control.split_terms(terms)
        assembled = p - c
        record(self.checks, "direction_source", assembled, direct, activity)
        for label, weight in self.weights.items():
            for kind, source in (("assembly", assembled), ("cantera", direct)):
                record(self.checks, f"{label}_{kind}", weight @ source, 0, weight @ activity)
        return activity

    def direct(self, temperature, concentrations):
        round_trip = control.set_concentrations(self.gas, temperature, concentrations)
        stats = self.checks.setdefault("concentration_round_trip", {})
        for key, value in round_trip.items():
            stats[key] = max(stats.get(key, 0), value)
        direction = np.r_[self.gas.forward_rates_of_progress, self.gas.reverse_rates_of_progress]
        return self.gas.net_production_rates, direction


class Node:
    """Mass action in u = c / peak, with third-body densities varying with u."""

    def __init__(self, chemistry, temperature, concentrations, peak, reference_activity, floor):
        self.chem = chemistry
        self.temperature = temperature
        self.concentrations = concentrations
        self.peak = peak
        self.floor = floor
        self.scale = np.maximum(reference_activity, floor)
        self.orders = chemistry.orders[:, chemistry.ids]
        self.source_matrix = chemistry.direction_nu[chemistry.ids]
        self.detailed = concentrations[chemistry.ids] / peak
        direct, rates_observed = chemistry.direct(temperature, concentrations)
        chemistry.verify_sources(rates_observed, direct)
        rates = np.r_[chemistry.gas.forward_rate_constants, chemistry.gas.reverse_rate_constants]
        scaled = concentrations.copy()
        scaled[chemistry.ids] = peak
        self.coefficient = rates * np.prod(scaled ** chemistry.orders, axis=1)
        fixed = concentrations.copy()
        fixed[chemistry.ids] = 0
        self.body0 = np.where(chemistry.third_body, chemistry.efficiency @ fixed, 1)
        self.body1 = chemistry.efficiency[:, chemistry.ids] * peak
        self.derivative_orders = np.maximum(
            self.orders[:, None, :] - np.eye(3, dtype=int)[None, :, :], 0)
        record(chemistry.checks, "mass_action_detailed", self.rates(self.detailed),
               rates_observed, rates_observed)
        self._detailed_direct = direct
        self._detailed_rates = rates_observed

    def rates(self, u):
        return self.coefficient * np.prod(u ** self.orders, axis=1) * (self.body0 + self.body1 @ u)

    def residual(self, u):
        return (self.source_matrix @ self.rates(u)) / self.scale

    def jacobian(self, u):
        monomials = np.prod(u ** self.orders, axis=1)
        derivatives = np.prod(u ** self.derivative_orders, axis=2) * self.orders
        body = self.body0 + self.body1 @ u
        dr_du = self.coefficient[:, None] * (
            derivatives * body[:, None] + monomials[:, None] * self.body1)
        return self.source_matrix @ dr_du

    def polish(self, u):
        # A few guarded Newton steps remove the interior bias of bounded least squares
        # at cold nodes, where the scaled residual can be small even far from a root.
        for _ in range(10):
            residual = self.residual(u)
            try:
                step = np.linalg.solve(self.jacobian(u) / self.scale[:, None], residual)
            except np.linalg.LinAlgError:
                break
            trial = u - step
            if not np.all(np.isfinite(trial)) or np.any(trial < 0):
                break
            if np.linalg.norm(self.residual(trial), np.inf) >= np.linalg.norm(residual, np.inf):
                break
            u = trial
        return u

    def candidate(self, start, label):
        start = np.where(start > 0, start, ROOT_ABS_PEAK)
        result = least_squares(self.residual, start, jac=lambda u: self.jacobian(u) /
                               self.scale[:, None], bounds=(0, np.inf), method="trf",
                               x_scale="jac", ftol=1e-13, xtol=1e-13, gtol=1e-14, max_nfev=100)
        u = self.polish(result.x)
        c = self.concentrations.copy()
        c[self.chem.ids] = u * self.peak
        direct, direction = self.chem.direct(self.temperature, c)
        record(self.chem.checks, "mass_action_candidate", self.rates(u), direction, direction)
        activity = self.chem.verify_sources(direction, direct)[self.chem.ids]
        source = direct[self.chem.ids]
        tolerance = control.SOURCE_ATOL + control.ROOT_RTOL * activity
        normalized = max(abs(source) / tolerance)
        raw_jacobian = self.jacobian(u) / self.peak[None, :]
        scaled = raw_jacobian * (u * self.peak)[None, :] / np.maximum(activity, self.floor)[:, None]
        singular = np.linalg.svd(scaled, compute_uv=False)
        eigenvalues = np.linalg.eigvals(raw_jacobian)
        return dict(start=label, u=u, residual=source, turnover=activity,
                    tolerance=tolerance, residual_over_tolerance=normalized,
                    jacobian=raw_jacobian, singular=singular, eigenvalues=eigenvalues,
                    boundary=bool(np.any(u == 0)), weak=bool(singular[-1] < control.WEAK_SLOPE),
                    non_attracting=bool(np.max(eigenvalues.real) >= 0),
                    pressure_Pa=self.chem.gas.P, solver_status=result.status, nfev=result.nfev)


def same_root(a, b):
    distance = np.abs(a["u"] - b["u"])
    scale = np.maximum(abs(a["u"]), abs(b["u"]))
    return np.all(distance <= ROOT_ABS_PEAK + ROOT_COMPARE_RTOL * scale)


def accepted(candidates):
    return [c for c in candidates if c["residual_over_tolerance"] <= 1]


def best(candidates):
    # Prefer a resolved interior root for continuation, otherwise continue from
    # the smallest residual that meets the Cantera acceptance rule.
    return min(candidates, key=lambda c: (c["boundary"], c["weak"],
                                          c["residual_over_tolerance"]), default=None)


def expand_starts(candidates):
    valid = accepted(candidates)
    return len(valid) != len(candidates) or any(not same_root(valid[0], c) for c in valid[1:])


def classify(candidates):
    valid = accepted(candidates)
    chosen = best(valid)
    if chosen is None:
        return "no_confirmed_root", [], best(candidates)
    clusters = []
    for c in sorted(valid, key=lambda c: (c["weak"], c["residual_over_tolerance"])):
        if not any(same_root(c, previous) for previous in clusters):
            clusters.append(c)
    if len(clusters) > 1:
        # Several tolerance-accepted points on a weak balance are unresolved.
        status = "multiple_roots" if sum(not c["weak"] for c in clusters) > 1 else "ambiguous"
    elif chosen["boundary"]:
        status = "boundary"
    elif chosen["weak"]:
        status = "weak_sensitivity"
    elif chosen["non_attracting"]:
        status = "non_attracting"
    else:
        status = "ok"
    return status, clusters, chosen


def load_profile(folder, chemistry):
    with np.load(folder / "profiles.npz") as archive:
        profile = dict(archive)
    meta = read_json(folder / "settings.json")
    n = meta["nodes"]
    require(list(profile["species"]) == chemistry.gas.species_names, "Species order mismatch")
    require(list(profile["radicals"]) == list(RADICALS), "Radical order mismatch")
    require(profile["c_det"].shape == (n, 9) and profile["c_qss"].shape == (n, 3),
            "Invalid concentration shape")
    require(np.array_equal(profile["negative_detail_mask"], profile["c_det"] < 0),
            "Negative trace mask mismatch")
    require(np.min(profile["c_det"]) >= -control.NEGATIVE_C_ATOL, "Negative detailed concentration")
    require(np.array_equal(profile["root_status"] == "ok", np.isfinite(profile["c_qss"])),
            "Invalid archived root mask")
    for key in ("x_m", "xi_m", "T_K", "hrr_W_m3", "c_det", "D_dir", "omega_cantera",
                "q_forward", "q_reverse"):
        require(profile[key].shape[0] == n and np.isfinite(profile[key]).all(),
                f"Invalid {key} in {folder}")
    require(np.all(np.diff(profile["x_m"]) > 0) and np.all(profile["T_K"] > 0), "Invalid grid or T")
    record(chemistry.checks, "peak_alignment", profile["xi_m"],
           profile["x_m"] - meta["peak_x_m"], profile["x_m"], atol=1e-17)
    record(chemistry.checks, "detailed_pressure", ct.gas_constant * profile["T_K"]
           * profile["c_det"].sum(axis=1), meta["pressure_Pa"], meta["pressure_Pa"], atol=1e-8)
    return profile, meta


def pilot_audit(folder, mechanism, chemistry, profile, meta):
    # Read the saved YAML independently and exercise the original scalar solver.
    flame = series.load_saved(folder / "flame.yaml", mechanism, 0.7, meta["solve"]["criteria"])
    rebuilt, rebuilt_meta = control.flame_data(flame, chemistry.gas, chemistry.nu)
    require(np.array_equal(rebuilt["x_m"], profile["x_m"]), "Saved flame grid mismatch")
    for key in ("c_det", "T_K", "hrr_W_m3", "q_forward", "q_reverse"):
        record(chemistry.checks, f"saved_flame_{key}", rebuilt[key], profile[key], profile[key])
    control.root_data(chemistry.gas, chemistry.kinetics, rebuilt, rebuilt_meta["checks"])
    for key in ("root_status", "root_count"):
        require(np.array_equal(rebuilt[key], profile[key]), f"Scalar pilot {key} mismatch")
    peak = profile["polynomial_scale"]
    for key in ("c_qss", "c_qss_trial"):
        finite = np.isfinite(profile[key])
        require(np.array_equal(finite, np.isfinite(rebuilt[key])), f"Scalar pilot {key} mask mismatch")
        record(chemistry.checks, f"scalar_reproduction_{key}", rebuilt[key][finite],
               profile[key][finite], profile[key][finite], rtol=control.ROOT_MERGE_RTOL,
               atol=control.SOURCE_ATOL)
    valid = np.isfinite(rebuilt["root_residual"])
    tolerance = control.SOURCE_ATOL + control.ROOT_RTOL * rebuilt["root_turnover"]
    require(np.all(abs(rebuilt["root_residual"][valid]) <= tolerance[valid]), "Scalar residual failure")
    series.diagnostics(rebuilt, chemistry.ids, 1)
    for key in ("valid_qss", "common_mask", "active_dir", "active_pair", "local_relative_mask"):
        require(np.array_equal(rebuilt[key], profile[key]), f"Scalar pilot {key} mismatch")
    return dict(status="passed", nodes=meta["nodes"], saved_yaml_sha256=sha(folder / "flame.yaml"),
                scalar_status_counts={s: dict(Counter(rebuilt["root_status"][:, col]))
                                      for col, s in enumerate(RADICALS)},
                max_error_over_peak=float(np.nanmax(abs(rebuilt["c_qss"] - profile["c_qss"]) / peak)),
                scalar_checks=rebuilt_meta["checks"])


def joint_nodes(profile, chemistry, deadline):
    ids = chemistry.ids
    detailed = profile["c_det"]
    peak = np.max(detailed[:, ids], axis=0)
    require(np.all(peak > 0), "Non-positive detailed peak")
    activity = profile["D_dir"][:, ids]
    floor = np.maximum(control.ACTIVITY_FRACTION * activity.max(axis=0), control.SOURCE_ATOL)
    nodes, candidates = [], []
    for i, (temperature, concentrations) in enumerate(zip(profile["T_K"], detailed)):
        require(time.time() < deadline, "Wall-clock deadline reached")
        node = Node(chemistry, temperature, concentrations, peak, activity[i], floor)
        record(chemistry.checks, "archived_source", node._detailed_direct, profile["omega_cantera"][i],
               profile["D_dir"][i])
        archive_rates = np.r_[profile["q_forward"][i], profile["q_reverse"][i]]
        record(chemistry.checks, "archived_direction_rates", node._detailed_rates, archive_rates,
               archive_rates)
        starts = [node.candidate(node.detailed, "detailed")]
        individual = profile["c_qss"][i] / peak
        if np.all(np.isfinite(individual)):
            starts.append(node.candidate(individual, "individual"))
        nodes.append(node)
        candidates.append(starts)
    for direction, order in (("from_upstream", range(len(nodes))),
                             ("from_downstream", range(len(nodes) - 1, -1, -1))):
        neighbor = None
        for i in order:
            require(time.time() < deadline, "Wall-clock deadline reached")
            seed = None
            if neighbor is not None:
                seed = nodes[i].candidate(neighbor["u"], direction)
                candidates[i].append(seed)
            neighbor = seed if seed and seed["residual_over_tolerance"] <= 1 else None
            if neighbor is None:
                neighbor = best(accepted(candidates[i]))
    for i, node in enumerate(nodes):
        require(time.time() < deadline, "Wall-clock deadline reached")
        if not expand_starts(candidates[i]):
            continue
        for col, species in enumerate(RADICALS):
            for factor in (0.1, 10.0):
                start = node.detailed.copy()
                start[col] *= factor
                candidates[i].append(node.candidate(start, f"detailed_{species}_x{factor:g}"))
    return peak, candidates


def node_arrays(profile, chemistry, peak, candidates):
    rows = []
    n = len(candidates)
    status = np.empty(n, dtype="U24")
    trial = np.full((n, 3), np.nan)
    joint = trial.copy()
    residual, tolerance, turnover, singular = (trial.copy() for _ in range(4))
    eigenvalues = np.full((n, 3), np.nan + 1j * np.nan)
    jacobian = np.full((n, 3, 3), np.nan)
    pressure = np.full(n, np.nan)
    counts = np.zeros(n, dtype=int)
    flags = {k: np.zeros(n, dtype=bool) for k in ("weak", "boundary", "non_attracting")}
    for i, group in enumerate(candidates):
        status[i], clusters, chosen = classify(group)
        counts[i] = len(clusters)
        c = chosen["u"] * peak
        trial[i] = c
        if status[i] == "ok":
            joint[i] = c
        for name, flag in flags.items():
            flag[i] = chosen[name]
        for destination, key in ((residual, "residual"), (tolerance, "tolerance"), (turnover, "turnover"),
                                 (singular, "singular"), (eigenvalues, "eigenvalues"),
                                 (jacobian, "jacobian"), (pressure, "pressure_Pa")):
            destination[i] = chosen[key]
        for c in group:
            row = dict(node=i, start=c["start"], confirmed=c["residual_over_tolerance"] <= 1,
                       residual_over_tolerance=c["residual_over_tolerance"],
                       sigma_min=c["singular"][-1], max_real_eigenvalue_s_1=max(c["eigenvalues"].real),
                       weak=c["weak"], boundary=c["boundary"], non_attracting=c["non_attracting"],
                       pressure_Pa=c["pressure_Pa"], solver_status=c["solver_status"], nfev=c["nfev"])
            for col, species in enumerate(RADICALS):
                row[f"c_{species}"] = c["u"][col] * peak[col]
                row[f"omega_{species}"] = c["residual"][col]
            rows.append(row)
    ids = chemistry.ids
    return dict(x_m=profile["x_m"], xi_m=profile["xi_m"], T_K=profile["T_K"],
                hrr_W_m3=profile["hrr_W_m3"], c_det=profile["c_det"][:, ids],
                c_det_all=profile["c_det"], negative_detail_mask=profile["negative_detail_mask"],
                species=profile["species"], radicals=np.array(RADICALS), polynomial_scale=peak,
                c_ind=profile["c_qss"], individual_status=profile["root_status"], c_joint=joint,
                trial_joint=trial, joint_status=status, confirmed_cluster_count=counts, **flags,
                residual=residual, tolerance=tolerance, turnover=turnover,
                singular_values=singular, eigenvalues_s_1=eigenvalues, jacobian_s_1=jacobian,
                pressure_Pa=pressure, pressure_delta_Pa=pressure - ct.one_atm), rows


def zone_rows(data, meta, phi, case):
    x = data["xi_m"]
    complete = np.ones(len(x), dtype=bool)
    rows = []
    for level in control.ZONE_LEVELS:
        (lo, hi), _ = control.boundaries(x, data["hrr_W_m3"], meta, level)
        require(hi + 0.025 <= x[-1], f"Incomplete product window for {phi}/{case}/{level}")
        for name, (left, right) in zip(series.MAIN_ZONES, ((x[0], lo), (lo, hi), (hi, hi + 0.025))):
            zone = control.Zone(x, left, right)
            for col, species in enumerate(RADICALS):
                det, ind, joint = (data[key][:, col] for key in ("c_det", "c_ind", "c_joint"))
                mask = np.isfinite(ind) & np.isfinite(joint)
                total = float(zone.integrate(det, complete))
                covered = float(zone.integrate(det, mask))
                floor = control.CONCENTRATION_FRACTION * data["polynomial_scale"][col] * zone.total_length
                coverage = covered / total if total > 0 else None
                reasons = {"joint": {}, "individual": {}}
                ambiguity = False
                for key, statuses in (("joint", data["joint_status"]),
                                      ("individual", data["individual_status"][:, col])):
                    for status in sorted(set(statuses) - {"ok"}):
                        touches = ~zone.interval_mask(statuses != status) & (zone.length > 0)
                        if touches.any():
                            lost = float(zone.length[touches].sum())
                            # Count clipped intervals touching the status. Reasons can overlap.
                            reasons[key][status] = dict(intervals=int(touches.sum()), length_m=lost)
                            ambiguity |= status in {"multiple", "multiple_roots", "ambiguous"}
                state = ("low_denominator" if covered <= floor else
                         "partial_coverage" if coverage < control.MIN_COVERAGE else
                         "ambiguous_branch" if ambiguity else "ok")
                sums = [float(series.absolute_integral(zone, v, mask))
                        for v in (ind - det, joint - det, joint - ind)]
                e_ind, e_joint, shift = [100 * value / covered if covered > floor else None
                                          for value in sums]
                maxima = {}
                for key, vector in (("ind", data["c_ind"]), ("joint", data["c_joint"]),
                                    ("shift", data["c_joint"] - data["c_ind"] + data["c_det"])):
                    record_ = series.maximum(dict(data, c_qss=vector), col, det, zone, left, right, mask)
                    maxima.update({f"{key}_{k}": value for k, value in record_.items()})
                rows.append(dict(phi=phi, case=case, level=level, zone=name, species=species,
                                 left_m=left, right_m=right, status=state, coverage_concentration=coverage,
                                 coverage_length=zone.length_coverage(mask), integral_detail=total,
                                 integral_covered=covered, integral_floor=floor,
                                 E_ind_pct=e_ind, E_joint_pct=e_joint,
                                 delta_E_pp=e_joint - e_ind if e_joint is not None else None,
                                 profile_shift_pct=shift,
                                 excluded=json.dumps(reasons, separators=(",", ":")), **maxima))
    return rows


def plot_profiles(output, completed):
    phis = [phi for phi in PILOTS if (phi, "main") in completed]
    if not phis:
        return
    fig, grid = plt.subplots(len(phis), 3, figsize=(11, 3.2 * len(phis)), squeeze=False,
                             layout="constrained")
    for row, phi in enumerate(phis):
        data, _ = completed[phi, "main"]
        for col, ax in enumerate(grid[row]):
            for key, label, style in (("c_det", "Детальный", "-"), ("c_ind", "Индивидуальный", "--"),
                                      ("c_joint", "Совместный", ":")):
                ax.plot(1000 * data["xi_m"], data[key][:, col], style, lw=1.6, label=label)
            ax.set(title=f"φ = {phi:g} · {('O', 'OH', 'HO₂')[col]}", xlim=(-0.6, 2.5),
                   xlabel="Относительно пика тепловыделения, мм", ylabel="кмоль/м³")
            ax.grid(alpha=0.25)
    grid[0, 0].legend(fontsize=8)
    fig.savefig(output / "metrics/joint_profiles.png", dpi=155)
    plt.close(fig)


def plot_delta(output, rows):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained", sharex=True)
    for ax, zone, title in zip(axes, series.MAIN_ZONES, ("Подогрев", "Реакция", "Продукты, 25 мм")):
        ax.axhline(0, color="0.5", lw=0.7)
        for species in RADICALS:
            vals = {row["phi"]: row["delta_E_pp"] for row in rows
                    if row["species"] == species and row["zone"] == zone and row["status"] == "ok"}
            ax.plot(series.PHIS, [vals.get(phi, np.nan) for phi in series.PHIS], ".-",
                    label=species.replace("2", "₂"))
        ax.set(title=title, xlabel="φ")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("ΔE, процентные пункты")
    axes[-1].legend()
    fig.savefig(output / "metrics/delta_e.png", dpi=155)
    plt.close(fig)


def hypothesis(rows):
    checks = []
    for phi in (1.5, 2.0):
        for zone, threshold in (("preheat", 10.0), ("products_25mm", 0.20)):
            variants = []
            for case in ("main", "wider_extra"):
                for level in control.ZONE_LEVELS:
                    row = next((r for r in rows if (r["phi"], r["case"], r["level"],
                                                    r["zone"], r["species"]) ==
                                (phi, case, level, zone, "HO2")), None)
                    delta = row["delta_E_pp"] if row else None
                    status = row["status"] if row else "missing"
                    passed = None if status != "ok" else (
                        abs(delta) >= threshold if zone == "preheat" else abs(delta) <= threshold)
                    variants.append(dict(case=case, level=level, status=status, delta_E_pp=delta,
                                         passed=passed))
            checks.append(dict(phi=phi, zone=zone, threshold_pp=threshold, variants=variants))
    verdicts = [[v["passed"] for v in check["variants"]] for check in checks]
    # An unresolved required comparison keeps the hypothesis open.
    if any(None in outcomes for outcomes in verdicts):
        verdict = "open"
    elif all(all(outcomes) for outcomes in verdicts):
        verdict = "supported"
    elif any(not any(outcomes) for outcomes in verdicts):
        verdict = "refuted"
    else:
        verdict = "open"
    return dict(verdict=verdict, checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--stage", choices=("pilot", "series"), required=True)
    parser.add_argument("--deadline", type=float, required=True, help="Common Unix deadline in seconds")
    args = parser.parse_args()
    output = args.output.resolve()
    source = SERIES / "results"
    for suffix in ("pilot", "joint_profiles", "metrics"):
        (output / suffix).mkdir(parents=True, exist_ok=True)
    mechanism = args.repo / "mechanisms/Warnatz.yaml"
    legacy = args.repo / "tools/qss_diagnostics/qss_manual_fr.py"
    passport = read_json(source / "settings.json")
    inputs = [mechanism, legacy, SERIES / "qss_series.py", Path(control.__file__)]
    hashes = {path.name: sha(path) for path in inputs}
    require(all(passport["sha256"][name] == digest for name, digest in hashes.items()),
            "Input hash does not match the archive passport")
    require(ct.__version__ == passport["versions"]["cantera"], "Cantera version differs from archive")
    chemistry = Chemistry(mechanism, legacy)
    audit_file = output / "audit.json"
    audit = dict(input_sha256=hashes, versions=dict(cantera=ct.__version__, scipy=scipy.__version__,
                                                   numpy=np.__version__, python=sys.version),
                 deadline_unix=args.deadline, cases={})
    if args.stage == "pilot":
        folder = series.case_directory(source, 0.7, "main")
        profile, meta = load_profile(folder, chemistry)
        audit["scalar_pilot"] = pilot_audit(folder, mechanism, chemistry, profile, meta)
        control.write_json(audit_file, audit)
        print(f"Scalar pilot passed at phi=0.7, {meta['nodes']} nodes", flush=True)
        plan = [(phi, "main") for phi in PILOTS]
    else:
        audit = read_json(audit_file)
        require(audit.get("pilot_passed") and audit["input_sha256"] == hashes
                and audit["deadline_unix"] == args.deadline, "Series requires both audited pilots")
        plan = [(phi, "main") for phi in series.PHIS if phi not in PILOTS]
        plan += [(phi, case) for phi in series.PHIS for case in ("wider_extra", "wider_velocity")
                 if (series.case_directory(source, phi, case) / "profiles.npz").exists()]

    all_rows = []
    completed = {}

    def target(phi, case, directory, extension):
        return output / directory / f"phi_{phi:.1f}_{case}.{extension}"

    if args.stage == "series":
        for phi in PILOTS:
            for extension in ("npz", "csv"):
                pilot = target(phi, "main", "pilot", extension)
                destination = target(phi, "main", "joint_profiles", extension)
                temporary = destination.with_suffix(".tmp")
                temporary.write_bytes(pilot.read_bytes())
                temporary.replace(destination)
            with np.load(target(phi, "main", "pilot", "npz")) as stored:
                data = dict(stored)
            meta = read_json(series.case_directory(source, phi, "main") / "settings.json")
            completed[phi, "main"] = data, meta
            all_rows.extend(zone_rows(data, meta, phi, "main"))

    for phi, case in plan:
        chemistry.checks.clear()
        archive = series.case_directory(source, phi, case)
        profile, meta = load_profile(archive, chemistry)
        peak, candidates = joint_nodes(profile, chemistry, args.deadline)
        data, trials = node_arrays(profile, chemistry, peak, candidates)
        rows = zone_rows(data, meta, phi, case)
        ok = data["joint_status"] == "ok"
        require(ok.any() and np.all(abs(data["residual"][ok]) <= data["tolerance"][ok]),
                f"Invalid joint solver acceptance on {phi}/{case}")
        directory = "pilot" if args.stage == "pilot" else "joint_profiles"
        np.savez_compressed(target(phi, case, directory, "npz"), **data)
        control.write_csv(target(phi, case, directory, "csv"), trials)
        audit["cases"][f"{phi:.1f}/{case}"] = dict(
            status_counts=dict(Counter(data["joint_status"])), nodes=len(ok),
            input_sha256={key: sha(archive / key) for key in ("profiles.npz", "settings.json")},
            source_checks=chemistry.checks.copy(),
            max_abs_residual=float(abs(data["residual"][ok]).max()),
            max_residual_over_tolerance=float((abs(data["residual"][ok]) / data["tolerance"][ok]).max()),
            pressure_delta_range_Pa=[float(data["pressure_delta_Pa"][ok].min()),
                                     float(data["pressure_delta_Pa"][ok].max())])
        completed[phi, case] = data, meta
        all_rows.extend(rows)
        control.write_json(audit_file, audit)
        file = output / ("pilot/zones.csv" if args.stage == "pilot" else "joint_zones.csv")
        control.write_csv(file, sorted(all_rows, key=lambda r: (r["phi"], r["case"], r["level"],
                                                                r["zone"], r["species"])))
        main_rows = [r for r in all_rows if r["case"] == "main" and r["level"] == 0.10]
        plot_delta(output, main_rows)
        if args.stage == "pilot":
            plot_profiles(output, completed)
        else:
            control.write_csv(output / "joint_zones_main.csv", main_rows)
            control.write_json(output / "hypothesis_g1.json", hypothesis(all_rows))
        print(f"{phi:.1f}/{case}: {ok.sum()}/{len(ok)} accepted; "
              f"{dict(Counter(data['joint_status']))}", flush=True)
    if args.stage == "pilot":
        audit["pilot_passed"] = True
        control.write_json(audit_file, audit)
    else:
        require(len(main_rows) == 63, "Primary matrix must contain 63 rows")
        print(f"G1: {hypothesis(all_rows)['verdict']}", flush=True)


if __name__ == "__main__":
    main()
