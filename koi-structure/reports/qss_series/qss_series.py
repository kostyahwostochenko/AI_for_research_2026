"""Solve the Warnatz series and reuse the audited phi=0.7 QSS diagnostics."""

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from pathlib import Path

import cantera as ct
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / "qss_phi07_control"
sys.path.insert(0, str(CONTROL))
import qss_phi07_control as control

PHIS = (0.5, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0)
WINDOWS = {"products_25mm": 0.025, "products_5mm": 0.005}
MAIN_ZONES = ("preheat", "reaction", "products_25mm")
TIGHT_GRID = dict(ratio=2.5, slope=0.0075, curve=0.015, prune=0.0)
EXTRA_GRID = dict(ratio=2.5, slope=0.00375, curve=0.0075, prune=0.0)
VELOCITY_GRID = dict(ratio=2.5, slope=0.001875, curve=0.00375, prune=0.0)
START_WIDTH = 0.06
MAX_GRID_POINTS = 4000


def new_flame(mechanism, phi, width, criteria):
    flame = control.initial_flame(mechanism, width)
    gas = flame.gas
    gas.TP = 300.0, ct.one_atm
    gas.set_equivalence_ratio(phi, "H2", "O2:1, N2:3.76")
    flame.inlet.T = gas.T
    flame.inlet.X = gas.X
    flame.set_refine_criteria(**criteria)
    return flame


def case_directory(run, phi, case):
    return run / f"phi_{phi:.1f}" / case


def load_saved(path, mechanism, phi, criteria, name="solution"):
    flame = new_flame(mechanism, phi, START_WIDTH, criteria)
    flame.restore(path, name=name)
    return flame


def window_length(flame):
    hrr = flame.heat_release_rate
    peak = int(hrr.argmax())
    return min(flame.grid[-1] - control.boundaries(
        flame.grid, hrr, dict(peak_node=peak, peak_hrr_W_m3=hrr[peak]), level
    )[0][1] for level in control.ZONE_LEVELS)


def solve_case(run, mechanism, phi, case="main", criteria=control.FINE_GRID, restart=None,
               width=START_WIDTH):
    folder = case_directory(run, phi, case)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "flame.yaml"
    if path.exists():
        return folder
    print(f"START phi={phi} case={case}", flush=True)
    if phi == 0.7 and case == "main":
        source = CONTROL / "flames.yaml"
        flame = load_saved(source, mechanism, phi, criteria, name="fine")
        if window_length(flame) >= WINDOWS["products_25mm"]:
            flame.save(path, name="solution", description="Restored control solution: fine")
            control.write_json(folder / "solve.json", dict(restored=str(source), name="fine",
                                                           criteria=criteria))
            return folder
    attempts = []
    for attempt in range(3):
        if restart is None:
            flame = new_flame(mechanism, phi, width, criteria)
        else:
            flame = load_saved(restart / "flame.yaml", mechanism, phi, criteria)
            flame.set_refine_criteria(**criteria)
            width = float(np.ptp(flame.grid))
        flame.set_max_grid_points(flame.flame, MAX_GRID_POINTS)
        flame.solve(loglevel=1, auto=restart is None)
        length = window_length(flame)
        attempts.append(dict(initial_width_m=width, width_m=float(np.ptp(flame.grid)),
                             downstream_available_m=float(length),
                             restart=str(restart) if restart else None))
        if length >= WINDOWS["products_25mm"]:
            flame.save(path, name="solution")
            control.write_json(folder / "solve.json", dict(attempts=attempts, criteria=criteria))
            return folder
        restart = None
        width = 2 * attempts[-1]["width_m"]
    raise ValueError(f"No full 25 mm window at phi={phi}: {attempts}")


def absolute_integral(zone, values, mask):
    return zone.integrate(values, mask, positive=True) + zone.integrate(-values, mask, positive=True)


def maximum(profile, col, c, zone, left, right, valid):
    x, temperature = profile["xi_m"], profile["T_K"]
    qss = profile["c_qss"][:, col]
    nodes = valid & (x >= left) & (x <= right)
    xi, t, det, recovered = x[nodes], temperature[nodes], c[nodes], qss[nodes]
    intervals = zone.interval_mask(valid)
    for edges, fractions in ((x[:-1] < left, zone.a), (x[1:] > right, zone.b)):
        mask = edges & intervals
        if mask.any():
            def at_boundary(values):
                return values[:-1][mask] + np.diff(values)[mask] * fractions[mask]

            xi, t, det, recovered = [np.r_[array, at_boundary(values)] for array, values in
                                    zip((xi, t, det, recovered), (x, temperature, c, qss))]
    keys = ("abs_error", "error_over_peak", "xi_m", "T_K", "c_det", "c_qss")
    if not len(xi):
        return {f"max_{key}": None for key in keys}
    k = int(np.argmax(abs(recovered - det)))
    error = abs(recovered[k] - det[k])
    return {f"max_{key}": float(value) for key, value in zip(
        keys, (error, error / profile["polynomial_scale"][col], xi[k], t[k], det[k], recovered[k])
    )}


def diagnostics(profile, ids, factor):
    c = profile["c_det"][:, ids]
    omega = profile["omega_cantera"][:, ids]
    d_dir, d_pair = (profile[key][:, ids] for key in ("D_dir", "D_pair"))
    peak = profile["polynomial_scale"]
    floor = control.ACTIVITY_FRACTION * factor * d_dir.max(axis=0)
    local_c_floor = control.CONCENTRATION_FRACTION * factor * peak
    recovered = profile["c_qss"]
    if factor != 1:
        trial, slope = profile["c_qss_trial"], profile["root_slope_s_1"]
        sensitivity = abs(slope * trial) / np.maximum(profile["root_turnover"],
                                                      np.maximum(floor, control.SOURCE_ATOL))
        use = (np.isin(profile["root_status"], ["ok", "weak_sensitivity"]) & (trial > 0) &
               (slope < 0) & (sensitivity >= control.WEAK_SLOPE * factor))
        recovered = np.where(use, trial, np.nan)
    delta = recovered - c
    slope = profile["detail_slope_s_1"]
    slope_floor = control.WEAK_SLOPE * factor * np.maximum.reduce(
        (d_dir, np.broadcast_to(floor, d_dir.shape), np.full_like(d_dir, control.SOURCE_ATOL))
    ) / peak
    usable_slope = np.isfinite(slope) & (abs(slope) >= slope_floor)
    valid = np.isfinite(delta)
    relative = valid & (c > local_c_floor)
    dir_mask, pair_mask = d_dir > floor, d_pair > floor
    profile.update(c_qss=recovered, delta_c=delta, abs_error=abs(delta),
                   error_over_peak=abs(delta) / peak, valid_qss=valid,
                   local_relative_error=control.point_ratio(abs(delta), c, relative),
                   local_relative_mask=relative,
                   epsilon_dir=control.point_ratio(abs(omega), d_dir, dir_mask),
                   epsilon_pair=control.point_ratio(abs(omega), d_pair, pair_mask),
                   active_dir=dir_mask, active_pair=pair_mask,
                   common_mask=valid & dir_mask & pair_mask,
                   detail_slope_floor_s_1=slope_floor, linear_mask=usable_slope,
                   linear_comparison_mask=usable_slope & valid,
                   delta_linear=control.point_ratio(-omega, slope, usable_slope))
    profile["linear_error"] = np.where(profile["linear_comparison_mask"],
                                       profile["delta_linear"] - delta, np.nan)
    return c, omega, d_dir, d_pair, floor, local_c_floor


def metrics(profile, meta, ids, phi, case, factor=1):
    c, omega, d_dir, d_pair, floor, local_c_floor = diagnostics(profile, ids, factor)
    x = profile["xi_m"]
    all_nodes = np.ones(len(x), dtype=bool)
    rows = []
    for level in control.ZONE_LEVELS:
        (lo, hi), extra = control.boundaries(x, profile["hrr_W_m3"], meta, level)
        meta.setdefault("zone_edges_xi_m", {})[str(level)] = [lo, hi]
        meta.setdefault("other_nodes_above_threshold", {})[str(level)] = extra
        limits = dict(preheat=(x[0], lo), reaction=(lo, hi), products_full=(hi, x[-1]),
                      whole=(x[0], x[-1]))
        for name, length in WINDOWS.items():
            if hi + length > x[-1]:
                raise ValueError(f"Incomplete {name} at phi={phi}, {case}, hrr={level}")
            limits[name] = (hi, hi + length)
        for name, (left, right) in limits.items():
            zone = control.Zone(x, left, right)
            for col, species in enumerate(control.RADICALS):
                row = dict(phi=phi, case=case, level=level, zone=name, species=species,
                           left_m=float(left), right_m=float(right), threshold_factor=factor)
                delta = profile["delta_c"][:, col]
                source = omega[:, col]
                denominators = (c[:, col], d_dir[:, col], d_pair[:, col])
                floors = np.array([local_c_floor[col], floor[col], floor[col]]) * zone.total_length
                totals = [zone.integrate(v, all_nodes) for v in denominators]
                own_masks = [profile[key][:, col] for key in ("valid_qss", "active_dir", "active_pair")]
                shared = profile["common_mask"][:, col]
                for prefix, masks in (("", own_masks), ("common_", [shared] * 3)):
                    coverages = []
                    for metric, denom, numerator, mask, total, minimum in zip(
                        ("E", "epsilon_dir", "epsilon_pair"), denominators, (delta, source, source),
                        masks, totals, floors
                    ):
                        integral = zone.integrate(denom, mask)
                        coverage = control.ratio(integral, total)
                        value = control.ratio(absolute_integral(zone, numerator, mask), integral,
                                              minimum)
                        status = ("low_denominator" if value is None else
                                  "ok" if coverage is not None and coverage >= control.MIN_COVERAGE
                                  else "partial_coverage")
                        tag = prefix + metric
                        row.update({tag: value, tag + "_status": status, tag + "_coverage": coverage,
                                    tag + "_length": zone.length_coverage(mask),
                                    tag + "_denominator": float(integral),
                                    tag + "_denominator_full": float(total),
                                    tag + "_denominator_floor": float(minimum)})
                        coverages.append(status == "ok")
                    if prefix:
                        row["common_eligible"] = all(coverages)
                linear = profile["linear_comparison_mask"][:, col]
                actual = absolute_integral(zone, delta, linear)
                actual_valid = absolute_integral(zone, delta, own_masks[0])
                linear_diff = absolute_integral(zone, profile["linear_error"][:, col], linear)
                row.update(linear_discrepancy=control.ratio(linear_diff, actual, floors[0]),
                           linear_actual_coverage=control.ratio(actual, actual_valid, floors[0]),
                           linear_length=zone.length_coverage(linear),
                           linear_c_coverage=control.ratio(zone.integrate(c[:, col], linear),
                                                             totals[0], floors[0]))
                row.update(maximum(profile, col, c[:, col], zone, left, right, own_masks[0]))
                rows.append(row)
    return rows


def analyse_case(folder, mechanism, gas, kinetics, phi, case):
    solve = json.loads((folder / "solve.json").read_text(encoding="utf-8"))
    flame = load_saved(folder / "flame.yaml", mechanism, phi, solve["criteria"])
    mixture = ct.Solution(str(mechanism))
    mixture.TP = 300.0, ct.one_atm
    mixture.set_equivalence_ratio(phi, "H2", "O2:1, N2:3.76")
    if not (np.allclose(flame.inlet.X, mixture.X, rtol=1e-12, atol=1e-15)
            and abs(flame.inlet.T - 300) < 1e-10 and abs(flame.P - ct.one_atm) < 1e-8
            and flame.energy_enabled and not flame.soret_enabled
            and flame.transport_model == "mixture-averaged"):
        raise ValueError(f"Unexpected flame inputs for phi={phi}, {case}")
    profile, meta = control.flame_data(flame, gas, kinetics[2])
    roots, degrees = control.root_data(gas, kinetics, profile, meta["checks"])
    meta.update(phi=phi, case=case, solve=solve, polynomial_degrees=degrees)
    meta["root_status_counts"] = {s: dict(Counter(profile["root_status"][:, col]))
                                  for col, s in enumerate(control.RADICALS)}
    profile["negative_detail_mask"] = profile["c_det"] < 0
    meta["negative_nodes_by_species"] = dict(zip(gas.species_names,
                                                profile["negative_detail_mask"].sum(0).tolist()))
    profile["temperature_interval_direction"] = np.sign(np.diff(profile["T_K"])).astype(np.int8)
    meta["temperature_decreasing_intervals"] = int((profile["temperature_interval_direction"] < 0).sum())
    meta["pressure_Pa"] = flame.P
    meta["actual_X_inlet"] = flame.inlet.X.tolist()
    ids = [gas.species_index(s) for s in control.RADICALS]
    profile["radical_species_indices"] = np.array(ids)
    rows = metrics(profile, meta, ids, phi, case)
    if case == "main":
        threshold_rows = [row for factor in (0.1, 10)
                          for row in metrics(profile.copy(), meta, ids, phi, case, factor)
                          if row["level"] == 0.10]
        control.write_csv(folder / "threshold_sensitivity.csv", threshold_rows)
    control.write_csv(folder / "roots.csv", roots)
    control.write_csv(folder / "zones.csv", rows)
    control.write_json(folder / "settings.json", meta)
    np.savez_compressed(folder / "profiles.npz", **profile)
    print(f"CHECKED phi={phi} case={case}: {meta['nodes']} nodes", flush=True)
    return profile, meta, rows


def primary_rows(rows):
    return [r for r in rows if r["level"] == 0.10 and r["zone"] in MAIN_ZONES]


def peak_rows(rows):
    return [r for r in rows if r["level"] == 0.10 and r["zone"] == "whole"]


def compare_cases(phi, name, reference, other):
    a, ma, ra = reference
    b, mb, rb = other
    profile_delta = control.compare_profiles(a, b, a["radical_species_indices"])
    reference_rows = {(r["species"], r["zone"]): r for r in primary_rows(ra) + peak_rows(ra)}
    comparisons = []
    for row in primary_rows(rb) + peak_rows(rb):
        species, zone = row["species"], row["zone"]
        base = reference_rows[species, zone]
        metrics_to_check = ("max_error_over_peak",) if zone == "whole" else (
            "E", "common_E", "common_epsilon_dir", "common_epsilon_pair")
        for key in metrics_to_check:
            status_key = key + "_status"
            if key.startswith("common_"):
                passed_a, passed_b = base["common_eligible"], row["common_eligible"]
            else:
                passed_a, passed_b = base.get(status_key, "ok") == "ok", row.get(status_key, "ok") == "ok"
            va, vb = base[key], row[key]
            diff = (vb - va) if passed_a and passed_b and va is not None and vb is not None else None
            flagged = passed_a != passed_b or (diff is not None and abs(diff) > max(0.002, 0.05 * abs(va)))
            comparisons.append(dict(phi=phi, check=name, species=species, zone=zone, metric=key,
                                    main=va, alternate=vb, main_eligible=passed_a,
                                    alternate_eligible=passed_b, difference=diff, flagged=flagged))
    details = dict(speed_fraction=mb["speed_m_s"] / ma["speed_m_s"] - 1,
                   outlet_temperature_delta_K=mb["T_outlet_K"] - ma["T_outlet_K"],
                   edge_delta_m=(np.array(mb["zone_edges_xi_m"]["0.1"]) -
                                 ma["zone_edges_xi_m"]["0.1"]).tolist(),
                   profile_delta=profile_delta)
    return comparisons, details


def association(rows):
    result = []
    for name in control.RADICALS:
        samples = [r for r in primary_rows(rows) if r["species"] == name and r["common_eligible"]]
        for zone in ("all", *MAIN_ZONES):
            selected = [r for r in samples if zone == "all" or r["zone"] == zone]
            for metric in ("common_epsilon_dir", "common_epsilon_pair"):
                x, y = [r[metric] for r in selected], [r["common_E"] for r in selected]
                coefficient = float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None
                result.append(dict(species=name, zone=zone, metric=metric, n=len(x), spearman=coefficient))
    return result


def analyse_series(run, mechanism, legacy, gas, kinetics):
    main = {phi: analyse_case(case_directory(run, phi, "main"), mechanism, gas, kinetics, phi, "main")
            for phi in PHIS}
    rows = [r for _, _, group in main.values() for r in group]
    selected = {PHIS[0], PHIS[-1]}
    selected.update(max((r for r in peak_rows(rows) if r["species"] == species),
                        key=lambda r: r["max_error_over_peak"])["phi"] for species in control.RADICALS)
    for species in control.RADICALS:
        candidates = [r for r in primary_rows(rows) if r["species"] == species and r["E_status"] == "ok"]
        if candidates:
            selected.add(max(candidates, key=lambda r: r["E"])["phi"])
    comparisons, check_details = [], {}
    for phi in sorted(selected):
        baseline = case_directory(run, phi, "main")
        width = main[phi][1]["width_m"]
        cases = {"tight": solve_case(run, mechanism, phi, "tight", TIGHT_GRID, restart=baseline),
                 "wide": solve_case(run, mechanism, phi, "wide", width=2 * width)}
        flagged = False
        for name, folder in cases.items():
            other = analyse_case(folder, mechanism, gas, kinetics, phi, name)
            diff, details = compare_cases(phi, name, main[phi], other)
            comparisons.extend(diff)
            check_details[f"{phi}/{name}"] = details
            radical_profile_change = max(details["profile_delta"][s]["max_over_reference_scale"]
                                         for s in control.RADICALS)
            flagged |= (any(r["flagged"] for r in diff) or abs(details["speed_fraction"]) > 0.005
                        or radical_profile_change > 0.01)
        if flagged:
            wide_width = json.loads((cases["wide"] / "settings.json").read_text(encoding="utf-8"))["width_m"]
            folder = solve_case(run, mechanism, phi, "wider_tight", TIGHT_GRID, width=2 * wide_width)
            extra = analyse_case(folder, mechanism, gas, kinetics, phi, "wider_tight")
            diff, details = compare_cases(phi, "wider_tight", main[phi], extra)
            comparisons.extend(diff)
            check_details[f"{phi}/wider_tight"] = details
            extra_folder = solve_case(run, mechanism, phi, "wider_extra", EXTRA_GRID, restart=folder)
            final = analyse_case(extra_folder, mechanism, gas, kinetics, phi, "wider_extra")
            diff, details = compare_cases(phi, "wider_extra", main[phi], final)
            comparisons.extend(diff)
            check_details[f"{phi}/wider_extra"] = details
            diff, details = compare_cases(phi, "wider_extra_vs_wider_tight", extra, final)
            comparisons.extend(diff)
            check_details[f"{phi}/wider_extra_vs_wider_tight"] = details
            if abs(details["speed_fraction"]) > 0.005:
                refined = solve_case(run, mechanism, phi, "wider_velocity", VELOCITY_GRID,
                                     restart=extra_folder)
                refined = analyse_case(refined, mechanism, gas, kinetics, phi, "wider_velocity")
                for name, reference in (("wider_velocity", main[phi]),
                                        ("wider_velocity_vs_wider_extra", final)):
                    diff, details = compare_cases(phi, name, reference, refined)
                    comparisons.extend(diff)
                    check_details[f"{phi}/{name}"] = details
    control.write_csv(run / "zones.csv", rows)
    control.write_csv(run / "maxima.csv", peak_rows(rows))
    control.write_csv(run / "sensitivity.csv", comparisons)
    control.write_csv(run / "association.csv", association(rows))
    control.write_json(run / "settings.json", dict(
        phi=list(PHIS), checks_phi=sorted(selected), checks=check_details,
        inlet_temperature_K=300, inlet_pressure_Pa=ct.one_atm, air_O2_N2=[1, 3.76],
        transport="mixture-averaged", soret=False, energy=True, initial_width_m=START_WIDTH,
        windows_m=WINDOWS, zone_levels=list(control.ZONE_LEVELS),
        fine_grid=control.FINE_GRID, tight_grid=TIGHT_GRID, extra_grid=EXTRA_GRID,
        velocity_grid=VELOCITY_GRID,
        steady_rtol_atol=control.STEADY, transient_rtol_atol=control.TRANSIENT,
        source_atol=control.SOURCE_ATOL, source_rtol=control.SOURCE_RTOL, root_rtol=control.ROOT_RTOL,
        real_rtol=control.REAL_RTOL, root_merge_rtol=control.ROOT_MERGE_RTOL,
        weak_slope=control.WEAK_SLOPE, negative_c_atol=control.NEGATIVE_C_ATOL,
        activity_fraction=control.ACTIVITY_FRACTION, concentration_fraction=control.CONCENTRATION_FRACTION,
        minimum_denominator_coverage=control.MIN_COVERAGE, max_grid_points=MAX_GRID_POINTS,
        numerical_screen=dict(metric_absolute=0.002, metric_relative=0.05, speed_fraction=0.005,
                              radical_profile_fraction_of_peak=0.01),
        mechanism=str(mechanism), legacy=str(legacy),
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                (mechanism, legacy, Path(__file__), CONTROL / "qss_phi07_control.py", CONTROL / "flames.yaml")},
        versions=dict(python=platform.python_version(), cantera=ct.__version__, numpy=np.__version__),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--solve-only", action="store_true")
    args = parser.parse_args()
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=True)
    mechanism = args.repo.resolve() / "mechanisms/Warnatz.yaml"
    legacy = args.repo.resolve() / "tools/qss_diagnostics/qss_manual_fr.py"
    gas = ct.Solution(str(mechanism))
    kinetics = control.audit(gas, legacy)
    control.write_csv(run / "reaction_map.csv", kinetics[-1])
    for phi in PHIS:
        solve_case(run, mechanism, phi)
    if not args.solve_only:
        analyse_series(run, mechanism, legacy, gas, kinetics)


if __name__ == "__main__":
    main()
