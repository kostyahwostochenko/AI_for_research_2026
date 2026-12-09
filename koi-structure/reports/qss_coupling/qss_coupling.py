"""Pairwise QSS closure and G2 diagnostics on archived Cantera profiles."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
JOINT = HERE.parent / "qss_joint"
sys.path.insert(0, str(JOINT))
import qss_joint as j
from qss_joint import np, plt, control, series, require

PAIRS = {"O_OH": (0, 1), "O_HO2": (0, 2), "OH_HO2": (1, 2)}
AMBIGUOUS = ("multiple", "multiple_roots", "ambiguous")


class PairChemistry:
    def __init__(self, chemistry, columns):
        self.ids = [chemistry.ids[col] for col in columns]
        self.gas = chemistry.gas
        self.checks = chemistry.checks
        self.direct = chemistry.direct
        self.verify_sources = chemistry.verify_sources


class PairNode(j.Node):
    """Reuse the original bounded solver and every candidate acceptance check."""
    def __init__(self, full, columns):
        self.full = full
        self.columns = np.array(columns)
        self.chem = PairChemistry(full.chem, columns)
        self.temperature = full.temperature
        self.concentrations = full.concentrations
        self.peak = full.peak[self.columns]
        self.floor = full.floor[self.columns]
        self.scale = full.scale[self.columns]
        self.detailed = full.detailed[self.columns]
        self.source_matrix = full.source_matrix[self.columns]

    def expanded(self, u):
        expanded = self.full.detailed.copy()
        expanded[self.columns] = u
        return expanded

    def rates(self, u):
        return self.full.rates(self.expanded(u))

    def jacobian(self, u):
        return self.full.jacobian(self.expanded(u))[np.ix_(self.columns, self.columns)]


def solve_pairs(profile, chemistry, peak, deadline):
    activity = profile["D_dir"][:, chemistry.ids]
    floor = np.maximum(control.ACTIVITY_FRACTION * activity.max(axis=0), control.SOURCE_ATOL)
    full_nodes = []
    for i, (temperature, concentrations) in enumerate(zip(profile["T_K"], profile["c_det"])):
        require(time.time() < deadline, "Deadline reached")
        node = j.Node(chemistry, temperature, concentrations, peak, activity[i], floor)
        j.record(chemistry.checks, "archived_source", node._detailed_direct,
                 profile["omega_cantera"][i], profile["D_dir"][i])
        archived = np.r_[profile["q_forward"][i], profile["q_reverse"][i]]
        j.record(chemistry.checks, "archived_direction_rates", node._detailed_rates, archived, archived)
        full_nodes.append(node)
    output, trials = {}, []
    for name, columns in PAIRS.items():
        nodes = [PairNode(node, columns) for node in full_nodes]
        candidate_groups = []
        for i, node in enumerate(nodes):
            require(time.time() < deadline, "Deadline reached")
            group = [node.candidate(node.detailed, "detailed")]
            seed = profile["c_qss"][i, node.columns] / node.peak
            if np.isfinite(seed).all():
                group.append(node.candidate(seed, "individual"))
            candidate_groups.append(group)
        for label, order in (("from_upstream", range(len(nodes))),
                             ("from_downstream", reversed(range(len(nodes))))):
            neighbor = None
            for i in order:
                require(time.time() < deadline, "Deadline reached")
                group = candidate_groups[i]
                seed = nodes[i].candidate(neighbor["u"], label) if neighbor is not None else None
                if seed is not None:
                    group.append(seed)
                neighbor = seed if seed is not None and seed["residual_over_tolerance"] <= 1 else (
                    j.best(j.accepted(group)))
        data = {"status": [], "c": [], "trial": [], "clusters": []}
        fields = ("residual", "tolerance", "turnover", "singular", "eigenvalues", "jacobian",
                  "pressure_Pa", "weak", "boundary", "non_attracting", "residual_over_tolerance")
        data.update({field: [] for field in fields})
        for i, (node, group) in enumerate(zip(nodes, candidate_groups)):
            require(time.time() < deadline, "Deadline reached")
            if j.expand_starts(group):
                for k, col in enumerate(columns):
                    for factor in (0.1, 10.0):
                        start = node.detailed.copy()
                        start[k] *= factor
                        group.append(node.candidate(start, f"detailed_{j.RADICALS[col]}_x{factor:g}"))
            status, clusters, chosen = j.classify(group)
            c = chosen["u"] * node.peak
            data["status"].append(status)
            data["c"].append(c if status == "ok" else [np.nan, np.nan])
            data["trial"].append(c)
            data["clusters"].append(len(clusters))
            for field in fields:
                data[field].append(chosen[field])
            for candidate in group:
                row = dict(pair=name, node=i, start=candidate["start"],
                           nfev=candidate["nfev"], solver_status=candidate["solver_status"])
                for field in ("residual_over_tolerance", "weak", "boundary", "non_attracting"):
                    row[field] = candidate[field]
                for k, col in enumerate(columns):
                    row[f"c_{j.RADICALS[col]}"] = candidate["u"][k] * node.peak[k]
                trials.append(row)
        output.update({f"{name}_{key}": np.asarray(value) for key, value in data.items()})
    return output, trials, full_nodes


def pair_value(pairs, name, col):
    return pairs[f"{name}_c"][:, PAIRS[name].index(col)]


def archive(path):
    with np.load(path) as data:
        return dict(data)


def inputs(phi, case, chemistry, audit):
    folder = series.case_directory(j.SERIES / "results", phi, case)
    profile, meta = j.load_profile(folder, chemistry)
    identifier = f"{phi:.1f}_{case}"
    fingerprints = audit["cases"][f"{phi:.1f}/{case}"]["input_sha256"]
    require(all(j.sha(folder / file) == digest for file, digest in fingerprints.items()),
            f"Archive changed for {identifier}")
    path = JOINT / "joint_profiles" / f"phi_{identifier}.npz"
    joint = archive(path)
    for left, right in (("x_m", "x_m"), ("xi_m", "xi_m"), ("T_K", "T_K"),
                        ("hrr_W_m3", "hrr_W_m3"), ("c_det_all", "c_det"),
                        ("c_ind", "c_qss"), ("individual_status", "root_status")):
        require(np.array_equal(joint[left], profile[right], equal_nan=joint[left].dtype.kind == "f"),
                f"Archive mismatch {identifier}: {left}")
    return profile, meta, joint, j.sha(path)


def coverage(zone, det, peak, mask, statuses):
    total = float(zone.integrate(det, np.ones(len(det), dtype=bool)))
    covered = float(zone.integrate(det, mask))
    fraction = covered / total if total > 0 else None
    floor = control.CONCENTRATION_FRACTION * peak * zone.total_length
    ambiguity = any(np.any((zone.length > 0) & (
        np.isin(s[:-1], AMBIGUOUS) | np.isin(s[1:], AMBIGUOUS))) for s in statuses)
    state = ("low_denominator" if covered <= floor else
             "partial_coverage" if fraction < control.MIN_COVERAGE else
             "ambiguous_branch" if ambiguity else "ok")
    return dict(status=state, coverage_concentration=fraction, integral_detail=total,
                integral_covered=covered, coverage_length=zone.length_coverage(mask),
                integral_floor=floor)


def measure(zone, mask, sample, den, absolute=True):
    if den is None:
        return None
    area = series.absolute_integral(zone, sample, mask) if absolute else zone.integrate(sample, mask)
    return float(100 * area / den)


def zonal(phi, case, joint, meta, pairs):
    x = joint["xi_m"]
    c0 = joint["c_ind"][:, 2]
    c_o = pair_value(pairs, "O_HO2", 2)
    c_oh = pair_value(pairs, "OH_HO2", 2)
    both = joint["c_joint"][:, 2]
    interaction = (both - c_oh) - (c_o - c0)
    a_o = ((c_o - c0) + (both - c_oh)) / 2
    a_oh = ((c_oh - c0) + (both - c_o)) / 2
    shift = both - c0
    mask = np.isfinite(a_o) & np.isfinite(a_oh)
    closure = np.abs((a_o + a_oh - shift)[mask])
    scale = np.maximum.reduce([abs(c[mask]) for c in (c0, c_o, c_oh, both)])
    require(mask.any() and np.all(closure <= 8 * np.finfo(float).eps * scale),
            "Pointwise decomposition failed")
    rows, maxima = [], []
    for level in control.ZONE_LEVELS:
        (lo, hi), _ = control.boundaries(x, joint["hrr_W_m3"], meta, level)
        for name, (left, right) in zip(series.MAIN_ZONES, ((x[0], lo), (lo, hi), (hi, hi + .025))):
            require(right <= x[-1], "Incomplete product window")
            zone = control.Zone(x, left, right)
            key = dict(phi=phi, case=case, level=level, zone=name, left_m=left, right_m=right)
            det = joint["c_det"][:, 2]
            main_status = [joint["individual_status"][:, 2], joint["joint_status"],
                           pairs["O_HO2_status"], pairs["OH_HO2_status"]]
            stats = coverage(zone, det, joint["polynomial_scale"][2], mask, main_status)
            den = stats["integral_covered"] if stats["integral_covered"] > stats["integral_floor"] else None
            row = dict(key, species="HO2", comparison="symmetric", **stats)
            for field, values in (("A_O", a_o), ("A_OH", a_oh), ("interaction", interaction),
                                  ("shift", shift)):
                row[field + "_pct"] = measure(zone, mask, values, den)
                row[field + "_signed_pct"] = measure(zone, mask, values, den, absolute=False)
            row["OH_to_O"] = row["A_OH_pct"] / row["A_O_pct"] if row["A_O_pct"] else None
            rows.append(row)
            for col in (0, 1):
                det = joint["c_det"][:, col]
                full = joint["c_joint"][:, col]
                delta = full - pair_value(pairs, "O_OH", col)
                valid = np.isfinite(delta)
                stats = coverage(zone, det, joint["polynomial_scale"][col], valid,
                                 [pairs["O_OH_status"], joint["joint_status"]])
                den = stats["integral_covered"] if stats["integral_covered"] > stats["integral_floor"] else None
                rows.append(dict(key, species=j.RADICALS[col], comparison="feedback", **stats,
                                 shift_pct=measure(zone, valid, delta, den),
                                 shift_signed_pct=measure(zone, valid, delta, den, absolute=False)))
            for col in range(3):
                det = joint["c_det"][:, col]
                variants = {"individual": joint["c_ind"][:, col], "triple": joint["c_joint"][:, col]}
                statuses = [joint["individual_status"][:, col], joint["joint_status"]]
                for pair, cols in PAIRS.items():
                    if col in cols:
                        variants[pair] = pair_value(pairs, pair, col)
                        statuses.append(pairs[f"{pair}_status"])
                shared = np.logical_and.reduce([np.isfinite(v) for v in variants.values()])
                stats = coverage(zone, det, joint["polynomial_scale"][col], shared, statuses)
                row = dict(key, species=j.RADICALS[col], **stats)
                for variant, values in variants.items():
                    valid = np.isfinite(values)
                    for suffix, use in (("common", shared), ("available", valid)):
                        compact = dict(joint, c_qss=values[:, None],
                                       polynomial_scale=[joint["polynomial_scale"][col]])
                        found = series.maximum(compact, 0, det, zone, left, right, use)
                        for field in ("max_error_over_peak", "max_xi_m"):
                            row[f"{variant}_{field}_{suffix}"] = found[field]
                    den = stats["integral_covered"] if stats["integral_covered"] > stats["integral_floor"] else None
                    row[f"{variant}_E_common_pct"] = measure(zone, shared, values - det, den)
                    row[f"{variant}_bias_common_pct"] = measure(zone, shared, values - det, den, False)
                maxima.append(row)
    for col in range(3):
        det = joint["c_det"][:, col]
        variants = {"individual": joint["c_ind"][:, col], "triple": joint["c_joint"][:, col]}
        variants.update({pair: pair_value(pairs, pair, col) for pair, cols in PAIRS.items() if col in cols})
        statuses = [joint["individual_status"][:, col], joint["joint_status"]]
        statuses.extend(pairs[f"{pair}_status"] for pair, cols in PAIRS.items() if col in cols)
        shared = np.logical_and.reduce([np.isfinite(v) for v in variants.values()])
        zone = control.Zone(x, x[0], x[-1])
        row = dict(phi=phi, case=case, level=None, zone="full_domain", left_m=x[0], right_m=x[-1],
                   species=j.RADICALS[col],
                   **coverage(zone, det, joint["polynomial_scale"][col], shared, statuses))
        for variant, values in variants.items():
            for suffix, use in (("common", shared), ("available", np.isfinite(values))):
                compact = dict(joint, c_qss=values[:, None],
                               polynomial_scale=[joint["polynomial_scale"][col]])
                found = series.maximum(compact, 0, det, zone, x[0], x[-1], use)
                for field in ("max_error_over_peak", "max_xi_m"):
                    row[f"{variant}_{field}_{suffix}"] = found[field]
        maxima.append(row)
    return rows, maxima, dict(a_O=a_o, a_OH=a_oh, interaction=interaction,
                               ho2_shift=shift, common_ho2_mask=mask,
                               closure_max=float(closure.max()))


def verdict(rows):
    checks = []
    for phi in (1.5, 2.0):
        for case in ("main", "wider_extra"):
            for level in control.ZONE_LEVELS:
                row = next((r for r in rows if (r["phi"], r["case"], r["level"],
                            r["zone"], r["comparison"]) == (phi, case, level, "preheat",
                                                           "symmetric")), None)
                valid = row is not None and row["status"] == "ok"
                checks.append(dict(phi=phi, case=case, level=level,
                                   status=row["status"] if row else "missing",
                                   A_O_pct=row["A_O_pct"] if row else None,
                                   A_OH_pct=row["A_OH_pct"] if row else None,
                                   min_magnitude=row["A_OH_pct"] >= 5 if valid else None,
                                   relative_dominance=row["A_OH_pct"] >= 1.5 * row["A_O_pct"]
                                   if valid else None))
    groups = [[r[criterion] for r in checks if r["phi"] == phi]
              for phi in (1.5, 2.0) for criterion in ("min_magnitude", "relative_dominance")]
    if any(None in group for group in groups):
        result = "open"
    elif all(all(group) for group in groups):
        result = "supported"
    elif any(not any(group) for group in groups):
        result = "refuted"
    else:
        result = "open"
    return dict(verdict=result, checks=checks)


def pilot_jacobian(full_nodes, pairs, joint):
    checks = {}
    for pair, cols in PAIRS.items():
        valid = np.flatnonzero(pairs[f"{pair}_status"] == "ok")
        require(len(valid) > 0, f"No accepted pilot root for {pair}")
        for i in np.unique(valid[np.linspace(0, len(valid) - 1, 15, dtype=int)]):
            node = PairNode(full_nodes[i], cols)
            c = node.concentrations.copy()
            c[node.chem.ids] = pairs[f"{pair}_c"][i]
            analytic = pairs[f"{pair}_jacobian"][i]
            # Use concentration-scaled columns to keep the check meaningful at trace levels.
            base, rates = node.chem.direct(node.temperature, c)
            activity = node.chem.verify_sources(rates, base)[node.chem.ids]
            numerical = []
            for species_id in node.chem.ids:
                step = c[species_id] * 1e-4
                delta = np.zeros_like(c)
                delta[species_id] = step
                high, _ = node.chem.direct(node.temperature, c + delta)
                low, _ = node.chem.direct(node.temperature, c - delta)
                numerical.append((high[node.chem.ids] - low[node.chem.ids]) / 2e-4)
            scaled = analytic * c[node.chem.ids][None, :]
            j.record(checks, pair, scaled, np.array(numerical).T,
                     np.maximum(activity, node.floor)[:, None], rtol=2e-7, atol=1e-20)
    return checks


def csv_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--stage", choices=("pilot", "series"), required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    require(time.time() < args.deadline, "Deadline reached")
    (HERE / "pair_profiles").mkdir(exist_ok=True)
    previous = j.read_json(JOINT / "audit.json")
    mechanism = args.repo / "mechanisms/Warnatz.yaml"
    legacy = args.repo / "tools/qss_diagnostics/qss_manual_fr.py"
    paths = (mechanism, legacy, j.SERIES / "qss_series.py", Path(control.__file__))
    hashes = {path.name: j.sha(path) for path in paths}
    require(hashes == previous["input_sha256"], "Input hash differs from G1")
    require(j.ct.__version__ == previous["versions"]["cantera"], "Cantera differs from G1")
    chemistry = j.Chemistry(mechanism, legacy)
    audit_path = HERE / "audit.json"
    pilot_key = (2.0, "main")
    plan = [pilot_key]
    if args.stage == "pilot":
        audit = dict(input_sha256=hashes, deadline=args.deadline, versions=previous["versions"],
                     cases={})
    else:
        audit = j.read_json(audit_path)
        require(audit.get("pilot_passed") and audit["deadline"] == args.deadline
                and audit["input_sha256"] == hashes, "Series requires a passed pilot")
        plan += [(phi, "main") for phi in series.PHIS if phi != 2.0]
        plan += [(phi, "wider_extra") for phi in (1.5, 2.0)]
    rows, maxima = [], []
    for phi, case in plan:
        chemistry.checks.clear()
        profile, meta, joint, digest = inputs(phi, case, chemistry, previous)
        name = f"phi_{phi:.1f}_{case}"
        path = HERE / "pair_profiles" / f"{name}.npz"
        if args.stage == "series" and (phi, case) == pilot_key:
            require(j.sha(path) == audit["cases"][name]["pair_sha256"]
                    and digest == audit["cases"][name]["joint_sha256"], "Pilot archives changed")
            pairs = archive(path)
            case_rows, case_maxima, diagnostics = zonal(phi, case, joint, meta, pairs)
        else:
            pairs, trials, full_nodes = solve_pairs(profile, chemistry, joint["polynomial_scale"],
                                                    args.deadline)
            case_rows, case_maxima, diagnostics = zonal(phi, case, joint, meta, pairs)
            stats = {}
            for pair in PAIRS:
                states = pairs[f"{pair}_status"]
                valid = states == "ok"
                residual = pairs[f"{pair}_residual_over_tolerance"][valid]
                require(valid.any() and np.all(residual <= 1), f"Invalid accepted root: {name}/{pair}")
                stats[pair] = dict(status=dict(Counter(states)), max_residual_over_tolerance=float(
                    residual.max()), min_sigma=float(pairs[f"{pair}_singular"][valid, -1].min()),
                    max_real_eigenvalue=float(pairs[f"{pair}_eigenvalues"][valid].real.max()))
            if args.stage == "pilot":
                audit["pilot_finite_difference"] = pilot_jacobian(full_nodes, pairs, joint)
                require(all(r["status"] == "ok" for r in case_rows
                            if r["comparison"] == "symmetric" and r["zone"] == "preheat"),
                        "Unresolved pilot preheat")
            np.savez_compressed(path, **pairs, **diagnostics, **{
                key: joint[key] for key in ("x_m", "xi_m", "T_K", "hrr_W_m3", "c_det",
                                            "c_ind", "c_joint", "negative_detail_mask")})
            csv_rows(path.with_suffix(".csv"), trials)
            audit["cases"][name] = dict(joint_sha256=digest, pair_sha256=j.sha(path),
                                        statuses=stats, nodes=len(joint["x_m"]),
                                        closure_max=diagnostics["closure_max"],
                                        source_checks=chemistry.checks.copy())
        rows.extend(case_rows)
        maxima.extend(case_maxima)
        csv_rows(HERE / "coupling_zones.csv", rows)
        csv_rows(HERE / "peak_errors.csv", maxima)
        control.write_json(HERE / "hypothesis_g2.json", verdict(rows))
        control.write_json(audit_path, audit)
        print(name, [(r["A_O_pct"], r["A_OH_pct"], r["status"]) for r in case_rows
                     if r["comparison"] == "symmetric" and r["zone"] == "preheat"
                     and r["level"] == .10], flush=True)
    if args.stage == "pilot":
        audit["pilot_passed"] = True
        control.write_json(audit_path, audit)
    else:
        require(len(rows) == 243 and len(maxima) == 270, "Incomplete output matrix")
        print("G2:", verdict(rows)["verdict"], flush=True)


if __name__ == "__main__":
    main()

