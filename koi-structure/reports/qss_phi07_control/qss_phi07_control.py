"""Reproduce the phi=0.7 Warnatz control with Cantera 3.2."""

import argparse
import ast
import csv
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import cantera as ct
import matplotlib
import numpy as np


RADICALS = ("O", "OH", "HO2")
PHI = 0.7
BASE_WIDTH = 0.02
BASE_GRID = dict(ratio=3.0, slope=0.03, curve=0.06, prune=0.0)
FINE_GRID = dict(ratio=2.5, slope=0.015, curve=0.03, prune=0.0)
STEADY = (1e-8, 1e-13)
TRANSIENT = (1e-6, 1e-12)
SOURCE_ATOL = 1e-20
SOURCE_RTOL = 1e-10
ROOT_RTOL = 1e-9
REAL_RTOL = 1e-7
ROOT_MERGE_RTOL = 1e-9
NEGATIVE_C_ATOL = 1e-16
ACTIVITY_FRACTION = 1e-10
CONCENTRATION_FRACTION = 1e-8
MIN_COVERAGE = 0.95
WEAK_SLOPE = 1e-6
ZONE_LEVELS = (0.05, 0.10, 0.20)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def initial_flame(mechanism, width):
    # FreeFlame setup from qss_manual_fr.py. Importing that script would run it.
    gas = ct.Solution(str(mechanism))
    gas.TP = 300.0, ct.one_atm
    gas.set_equivalence_ratio(PHI, "H2", "O2:1.0, N2:3.76")
    flame = ct.FreeFlame(gas, width=width)
    flame.energy_enabled = True
    flame.transport_model = "mixture-averaged"
    flame.soret_enabled = False
    flame.flame.set_steady_tolerances(default=STEADY)
    flame.flame.set_transient_tolerances(default=TRANSIENT)
    return flame


def solve_flames(mechanism, output):
    states = output / "flames.yaml"
    flame = initial_flame(mechanism, BASE_WIDTH)
    flame.set_refine_criteria(**BASE_GRID)
    flame.solve(loglevel=1, auto=True)
    flame.save(states, name="base")
    base_width = float(np.ptp(flame.grid))

    flame.set_refine_criteria(**FINE_GRID)
    flame.solve(loglevel=1, auto=False)
    flame.save(states, name="fine")
    if not np.isclose(np.ptp(flame.grid), base_width, rtol=1e-13, atol=0):
        raise ValueError("Grid refinement changed the reference width")

    flame = initial_flame(mechanism, 2 * base_width)
    flame.set_refine_criteria(**FINE_GRID)
    flame.solve(loglevel=1, auto=True)
    flame.save(states, name="wide")
    return base_width


def side(text):
    return dict(Counter(p.strip() for p in text.split("+") if p.strip() != "M'"))


def audit(gas, legacy):
    tree = ast.parse(legacy.read_text(encoding="utf-8-sig"))
    manual = next(ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id == "balances")
    directions = next(node.iter.elts for node in tree.body if isinstance(node, ast.For)
                      and isinstance(node.iter, ast.List) and len(node.iter.elts) == 38)
    if gas.n_species != 9 or gas.n_reactions != 19 or gas.thermo_model != "ideal-gas":
        raise ValueError("Expected the complete ideal-gas Warnatz mechanism")
    reactants = gas.reactant_stoich_coeffs.T
    products = gas.product_stoich_coeffs.T
    nu = (products - reactants).T
    efficiency = np.zeros_like(reactants)
    third_body = np.zeros(gas.n_reactions, dtype=bool)
    rows = []
    for j, reaction in enumerate(gas.reactions()):
        if not reaction.reversible or reaction.orders or reaction.rate.type != "Arrhenius":
            raise ValueError(reaction.equation)
        if not np.all(reactants[j] == reactants[j].astype(int)) or not np.all(
            products[j] == products[j].astype(int)
        ):
            raise ValueError("Noninteger mass-action order")
        if reaction.third_body is not None:
            third_body[j] = True
            if not reaction.third_body.mass_action:
                raise ValueError(reaction.equation)
            efficiency[j] = [reaction.third_body.efficiency(s) for s in gas.species_names]
        for offset, (left, right) in enumerate(((reaction.reactants, reaction.products),
                                                (reaction.products, reaction.reactants))):
            number, index, equation = directions[2*j + offset].elts
            n = ast.literal_eval(number)
            eq = ast.literal_eval(equation)
            expected_rate = "Qr" if offset else "Qf"
            if (n != 2*j + offset + 1 or index.value.id != expected_rate
                    or ast.literal_eval(index.slice) != j or tuple(map(side, eq.split(" -> ")))
                    != (left, right) or ("M'" in eq) != third_body[j]):
                raise ValueError(f"Manual reaction mismatch at R{n}")
            row = dict(direction=f"R{n}", cantera_index=j, equation=eq,
                       cantera_pair=reaction.equation)
            for name in RADICALS:
                coeff = (-1 if offset else 1) * nu[gas.species_index(name), j]
                if manual[name].get(n, 0) != coeff:
                    raise ValueError(f"Manual balance mismatch for {name} at R{n}")
                row[name] = int(coeff)
            rows.append(row)
    return reactants.astype(int), products.astype(int), nu, efficiency, third_body, rows


def split_terms(terms):
    production = np.maximum(terms, 0).sum(axis=-1)
    consumption = -np.minimum(terms, 0).sum(axis=-1)
    return production, consumption, np.maximum(production, consumption)


def check_close(calculated, reference, scale, label, rtol=SOURCE_RTOL, atol=SOURCE_ATOL):
    error = np.abs(calculated - reference)
    scaled = error / (atol + rtol * np.abs(scale))
    if not np.all(scaled <= 1):
        raise ValueError(f"{label}: largest error/tolerance = {np.max(scaled):.6g}")
    return dict(max_absolute=float(error.max()), max_error_over_tolerance=float(scaled.max()))


def flame_data(flame, gas, nu):
    qf = flame.forward_rates_of_progress.T
    qr = flame.reverse_rates_of_progress.T
    reference = flame.net_production_rates.T
    directions = np.stack((qf[:, None, :] * nu, -qr[:, None, :] * nu), axis=-1)
    directions = directions.reshape(len(flame.grid), gas.n_species, -1)
    pairs = (qf - qr)[:, None, :] * nu
    p_dir, c_dir, act_dir = split_terms(directions)
    p_pair, c_pair, act_pair = split_terms(pairs)
    omega_dir, omega_pair = p_dir - c_dir, p_pair - c_pair
    checks = {
        "source_directions": check_close(omega_dir, reference, act_dir, "direction source"),
        "source_pairs": check_close(omega_pair, reference, act_dir, "pair source"),
    }
    if np.any(act_pair > act_dir + SOURCE_ATOL + SOURCE_RTOL * act_dir):
        raise ValueError("The pair denominator exceeds the directional denominator")
    weights = {element: np.array([gas.n_atoms(s, element) for s in gas.species_names])
               for element in gas.element_names}
    weights["mass"] = gas.molecular_weights
    for label, weight in weights.items():
        if label != "mass" and np.any(weight @ nu):
            raise ValueError(f"Unbalanced {label} stoichiometry")
        for kind, omega in (("directions", omega_dir), ("pairs", omega_pair)):
            checks[f"{label}_{kind}"] = check_close(
                omega @ weight, 0, act_dir @ weight, f"{label} conservation ({kind})"
            )
    x = flame.grid.copy()
    hrr = flame.heat_release_rate
    temperature = flame.T
    velocity = flame.velocity
    i_peak = int(hrr.argmax())
    if not (velocity[0] > 0 and temperature[-1] > temperature[0] + 100
            and 0 < i_peak < len(x) - 1 and hrr[i_peak] > 0):
        raise ValueError("Flame did not meet the burning-solution checks")
    # Quadratic interpolation of the main peak makes alignment less grid dependent.
    peak_x = x[i_peak]
    a, b, d = np.polyfit(x[i_peak-1:i_peak+2] - peak_x, hrr[i_peak-1:i_peak+2], 2)
    peak_offset = -b / (2*a) if a < 0 else 0
    if not x[i_peak-1] <= peak_x + peak_offset <= x[i_peak+1]:
        peak_offset = 0
    peak_hrr = (a * peak_offset + b) * peak_offset + d
    concentrations = flame.X.T * (flame.P / (ct.gas_constant * temperature[:, None]))
    if np.min(concentrations) < -NEGATIVE_C_ATOL:
        raise ValueError(f"Negative detailed concentration: {concentrations.min():.6g}")
    data = dict(x_m=x, xi_m=x - peak_x - peak_offset, T_K=temperature, hrr_W_m3=hrr,
                density_kg_m3=flame.density, velocity_m_s=velocity, c_det=concentrations,
                q_forward=qf, q_reverse=qr, omega_cantera=reference,
                omega_directions=omega_dir, omega_pairs=omega_pair,
                terms_dir=directions, terms_pair=pairs,
                P_dir=p_dir, C_dir=c_dir, D_dir=act_dir, P_pair=p_pair, C_pair=c_pair,
                D_pair=act_pair, species=np.array(gas.species_names))
    metadata = dict(nodes=len(x), x_min_m=float(x[0]), x_max_m=float(x[-1]),
                    width_m=float(np.ptp(x)), peak_x_m=float(peak_x + peak_offset),
                    peak_hrr_W_m3=float(peak_hrr), peak_node=i_peak,
                    speed_m_s=float(velocity[0]), T_inlet_K=float(temperature[0]),
                    T_outlet_K=float(temperature[-1]), min_spacing_m=float(np.diff(x).min()),
                    max_spacing_m=float(np.diff(x).max()),
                    min_concentration=float(concentrations.min()), checks=checks)
    return data, metadata


def set_concentrations(gas, temperature, concentrations):
    mass = concentrations * gas.molecular_weights
    gas.set_unnormalized_mass_fractions(mass / mass.sum())
    gas.TD = temperature, mass.sum()
    return check_close(gas.concentrations, concentrations, concentrations,
                       "Cantera concentration round trip", rtol=1e-12, atol=1e-24)


def root_data(gas, kinetics, data, checks):
    reactants, products, nu, efficiencies, third_body, _ = kinetics
    orders = np.concatenate((reactants, products))
    direction_nu = np.concatenate((nu, -nu), axis=1)
    efficiencies = np.tile(efficiencies, (2, 1))
    third_body = np.tile(third_body, 2)
    ids = [gas.species_index(s) for s in RADICALS]
    c_det = data["c_det"]
    peaks = np.max(c_det[:, ids], axis=0)
    assert np.all(peaks > 0)
    degrees = [int(np.max((orders[:, i] + (efficiencies[:, i] != 0))[direction_nu[i] != 0]))
               for i in ids]
    if degrees != [3, 3, 2]:
        raise ValueError(f"Unexpected source polynomial degrees: {degrees}")
    metadata = dict(zip(RADICALS, degrees))
    shape = (len(c_det), len(ids))
    c_qss = np.full(shape, np.nan)
    root_count = np.zeros(shape, dtype=int)
    status = np.full(shape, "unprocessed", dtype="U32")
    coeffs = np.zeros((*shape, 4))
    candidates = []
    slopes = np.full(shape, np.nan)
    residuals = np.full(shape, np.nan)
    sensitivities = np.full(shape, np.nan)
    trial_roots = np.full(shape, np.nan)
    trial_turnover = np.full(shape, np.nan)
    node_slope = np.empty(shape)
    peak_activity = data["D_dir"][:, ids].max(axis=0)

    for index, (temperature, concentrations) in enumerate(zip(data["T_K"], c_det)):
        set_concentrations(gas, temperature, concentrations)
        rates = np.concatenate((gas.forward_rate_constants, gas.reverse_rate_constants))
        observed = np.r_[data["q_forward"][index], data["q_reverse"][index]]
        for col, (species, scale) in enumerate(zip(ids, peaks)):
            # u = c_s / max(c_det_s). Replace c_s by its scale before collecting powers of u.
            fixed = concentrations.copy()
            fixed[species] = scale
            mass_action = rates * np.prod(fixed ** orders, axis=1)
            fixed[species] = 0
            constant_body = np.where(third_body, efficiencies @ fixed, 1)
            linear_body = efficiencies[:, species] * scale
            powers = orders[:, species]
            u_det = concentrations[species] / scale
            reconstructed = mass_action * u_det**powers * (constant_body + linear_body*u_det)
            result = check_close(reconstructed, observed, observed, "mass action at c_det")
            for key, value in result.items():
                checks[f"mass_action_{key}"] = max(checks.get(f"mass_action_{key}", 0), value)
            weighted = mass_action * direction_nu[species]
            coeff = np.bincount(powers, weights=weighted * constant_body, minlength=4)
            coeff += np.bincount(powers + 1, weights=weighted * linear_body, minlength=4)
            coeffs[index, col] = coeff
            poly = np.polynomial.Polynomial(np.trim_zeros(coeff, "b") if coeff.any() else [0])
            derivative = poly.deriv()
            node_slope[index, col] = derivative(u_det) / scale
            canonical = data["omega_cantera"][index, species]
            activity = data["D_dir"][index, species]
            result = check_close(poly(u_det), canonical, activity, "polynomial at c_det")
            for key, value in result.items():
                checks[f"polynomial_{key}"] = max(checks.get(f"polynomial_{key}", 0), value)
            if not coeff.any():
                status[index, col] = "degenerate"
                continue
            roots = (poly / np.max(np.abs(coeff))).roots()
            real = sorted(float(z.real) for z in roots
                          if abs(z.imag) <= REAL_RTOL * max(abs(z.real), 1e-14)
                          and z.real >= 0)
            confirmed = []
            rejected = False
            for u in real:
                # One safeguarded Newton polishing step improves the residual
                # while preserving repeated roots from the companion matrix.
                slope = float(derivative(u))
                if slope:
                    update = u - poly(u)/slope
                    if update >= 0 and abs(update-u) <= REAL_RTOL*max(u, 1e-14):
                        u = float(update)
                trial = concentrations.copy()
                trial[species] = u * scale
                set_concentrations(gas, temperature, trial)
                direct = float(gas.net_production_rates[species])
                direction = np.r_[gas.forward_rates_of_progress, gas.reverse_rates_of_progress]
                _, _, turnover = split_terms(direction * direction_nu[species])
                slope = float(derivative(u) / scale)
                sensitivity = abs(slope * trial[species]) / max(
                    turnover, ACTIVITY_FRACTION * peak_activity[col], SOURCE_ATOL
                )
                tolerance = SOURCE_ATOL + ROOT_RTOL * turnover
                accepted = abs(direct) <= tolerance and abs(poly(u)) <= tolerance
                candidates.append(dict(node=index, species=RADICALS[col], c_root=trial[species],
                                       pressure_Pa=gas.P, derivative_s_1=slope,
                                       cantera_residual=direct, polynomial_residual=poly(u),
                                       turnover=turnover, tolerance=tolerance,
                                       sensitivity=sensitivity, confirmed=accepted))
                if accepted:
                    if not confirmed or not np.isclose(u, confirmed[-1][0],
                                                       rtol=ROOT_MERGE_RTOL, atol=0):
                        confirmed.append((u, direct, slope, sensitivity, turnover))
                else:
                    rejected = True
            root_count[index, col] = len(confirmed)
            if rejected:
                status[index, col] = "root_validation_failed"
            elif len(confirmed) != 1:
                status[index, col] = "multiple" if confirmed else "no_nonnegative_root"
            else:
                u, residual, slope, sensitivity, turnover = confirmed[0]
                residuals[index, col] = residual
                slopes[index, col] = slope
                sensitivities[index, col] = sensitivity
                trial_roots[index, col] = u * scale
                trial_turnover[index, col] = turnover
                if u == 0:
                    outcome = "boundary"
                elif sensitivities[index, col] < WEAK_SLOPE:
                    outcome = "weak_sensitivity"
                elif slopes[index, col] >= 0:
                    outcome = "non_attracting"
                else:
                    outcome = "ok"
                    c_qss[index, col] = u * scale
                status[index, col] = outcome
    data.update(c_qss=c_qss, c_qss_trial=trial_roots, root_turnover=trial_turnover,
                root_status=status, root_count=root_count,
                root_residual=residuals, root_slope_s_1=slopes, root_sensitivity=sensitivities,
                detail_slope_s_1=node_slope, omega_polynomial_coeff=coeffs,
                polynomial_scale=peaks, radicals=np.array(RADICALS))
    return candidates, metadata


def boundaries(x, hrr, metadata, level):
    threshold = level * metadata["peak_hrr_W_m3"]
    above = hrr >= threshold
    j = metadata["peak_node"]
    before = np.flatnonzero(~above[:j])
    after = np.flatnonzero(~above[j:]) + j
    if not len(before) or not len(after) or not above[j]:
        raise ValueError(f"No two crossings for heat release level {level}")
    l, r = before[-1], after[0]
    lo = np.interp(threshold, hrr[l:l+2], x[l:l+2])
    hi = np.interp(threshold, hrr[r-1:r+1][::-1], x[r-1:r+1][::-1])
    return [float(lo), float(hi)], int(above[:l].sum() + above[r+1:].sum())


class Zone:
    """Linear interpolation on original intervals clipped to a physical zone."""

    def __init__(self, x, lo, hi):
        length = np.diff(x)
        left = np.maximum(x[:-1], lo)
        right = np.minimum(x[1:], hi)
        self.a = (left - x[:-1]) / length
        self.b = (right - x[:-1]) / length
        self.length = np.maximum(right - left, 0)
        self.total_length = hi - lo

    def interval_mask(self, mask):
        return (self.length > 0) & mask[:-1] & mask[1:]

    def integrate(self, values, mask, positive=False):
        valid = self.interval_mask(mask)
        start = values[:-1][valid]
        change = values[1:][valid] - start
        shape = (-1,) + (1,) * (values.ndim - 1)
        left = start + change * self.a[valid].reshape(shape)
        right = start + change * self.b[valid].reshape(shape)
        width = self.length[valid].reshape(shape)
        if positive:
            p, q = np.maximum(left, 0), np.maximum(right, 0)
            # At a sign change integrate only the positive triangle.
            span = np.abs(left - right)
            crossing = (left * right < 0)
            width = width * np.divide(np.maximum(p, q), span, out=np.ones_like(left),
                                      where=crossing)
            left, right = p, q
        return np.sum(0.5 * (left + right) * width, axis=0)

    def length_coverage(self, mask):
        return float(self.length[self.interval_mask(mask)].sum() / self.total_length)


def ratio(numerator, denominator, floor=0):
    return float(numerator / denominator) if denominator > floor else None


def point_ratio(numerator, denominator, mask):
    return np.divide(numerator, denominator, where=mask, out=np.full_like(numerator, np.nan))


def make_metrics(data, metadata, gas, case, product_window, sensitivity_factor=1):
    x, temperature = data["xi_m"], data["T_K"]
    ids = [gas.species_index(s) for s in RADICALS]
    c_det = data["c_det"][:, ids]
    detail_abs_error = np.abs(data["c_qss"] - c_det)
    valid = np.isfinite(detail_abs_error)
    omega = data["omega_cantera"][:, ids]
    peaks = data["polynomial_scale"]
    if sensitivity_factor != 1:
        # Reapply only the numerical filters to the already confirmed roots.
        eligible_root = np.isin(data["root_status"], ["ok", "weak_sensitivity"])
        recovery = data["c_qss_trial"]
        adjusted = abs(data["root_slope_s_1"] * recovery) / np.maximum(
            data["root_turnover"], np.maximum(
                ACTIVITY_FRACTION * sensitivity_factor * data["D_dir"][:, ids].max(axis=0),
                SOURCE_ATOL
            )
        )
        valid = eligible_root & (recovery > 0) & (data["root_slope_s_1"] < 0) & (
            adjusted >= WEAK_SLOPE * sensitivity_factor
        )
        data["c_qss"] = np.where(valid, recovery, np.nan)
        updated = np.where(adjusted < WEAK_SLOPE * sensitivity_factor, "weak_sensitivity",
                           np.where(data["root_slope_s_1"] < 0, "ok", "non_attracting"))
        data["root_status"] = np.where(eligible_root, updated, data["root_status"])
        detail_abs_error = np.abs(data["c_qss"] - c_det)
    concentration_fraction = CONCENTRATION_FRACTION * sensitivity_factor
    sol_mask = valid & (c_det > concentration_fraction * peaks)
    d_dir, d_pair = (data[key][:, ids] for key in ("D_dir", "D_pair"))
    activity_floor = ACTIVITY_FRACTION * sensitivity_factor * d_dir.max(axis=0)
    active_dir, active_pair = d_dir > activity_floor, d_pair > activity_floor
    common = valid & active_dir & active_pair
    data.update(delta_c=data["c_qss"] - c_det, abs_error=detail_abs_error,
                error_over_peak=detail_abs_error / peaks,
                local_relative_error=point_ratio(detail_abs_error, c_det, sol_mask),
                local_relative_mask=sol_mask, epsilon_dir=point_ratio(abs(omega), d_dir, active_dir),
                epsilon_pair=point_ratio(abs(omega), d_pair, active_pair),
                active_dir=active_dir, active_pair=active_pair, common_mask=common)
    all_nodes = np.ones(len(x), dtype=bool)
    rows, contributions = [], []
    for level in ZONE_LEVELS:
        (lo, hi), extra = boundaries(x, data["hrr_W_m3"], metadata, level)
        metadata.setdefault("zone_edges_xi_m", {})[str(level)] = [lo, hi]
        metadata.setdefault("other_nodes_above_threshold", {})[str(level)] = extra
        limits = [("preheat", x[0], lo), ("reaction", lo, hi), ("products", hi, x[-1]),
                  ("whole", x[0], x[-1])]
        if level == 0.10 and product_window is not None:
            limits.append(("products_fixed", hi, min(hi + product_window, x[-1])))
        for zone_name, start, end in limits:
            zone = Zone(x, start, end)
            inside = ((x >= start) & (x <= end)).copy()
            for col, species in enumerate(RADICALS):
                yes = valid[:, col]
                same = common[:, col]
                c = c_det[:, col]
                local_floor = concentration_fraction * peaks[col]
                chemistry_floor = activity_floor[col] * zone.total_length
                concentration_floor = local_floor * zone.total_length
                delta = data["delta_c"][:, col]
                source = omega[:, col]
                d = d_dir[:, col]
                p = d_pair[:, col]

                def absolute_integral(values, mask):
                    return zone.integrate(values, mask, positive=True) + zone.integrate(
                        -values, mask, positive=True
                    )

                dc_all = zone.integrate(c, all_nodes)
                d_all = zone.integrate(d, all_nodes)
                p_all = zone.integrate(p, all_nodes)
                dc_valid = zone.integrate(c, yes)
                dc_common, d_common, p_common = (zone.integrate(f, same) for f in (c, d, p))
                err = absolute_integral(delta, yes)
                omega_all = absolute_integral(source, all_nodes)
                omega_common = absolute_integral(source, same)
                c_coverage = ratio(dc_valid, dc_all)
                length = zone.length_coverage(yes)
                root_coverage = min(length, c_coverage or 0)
                shared_cover = [zone.length_coverage(same), ratio(dc_common, dc_all),
                                ratio(d_common, d_all), ratio(p_common, p_all)]
                eligible = (min(v or 0 for v in shared_cover) >= MIN_COVERAGE
                            and dc_common > concentration_floor
                            and min(d_common, p_common) > chemistry_floor)
                indices = np.flatnonzero(inside & yes)
                imax = (indices[detail_abs_error[indices, col].argmax()] if len(indices) else None)
                eps_dir = ratio(omega_all, d_all, chemistry_floor)
                eps_pair = ratio(omega_all, p_all, chemistry_floor)
                row = dict(case=case, zone_level=level, zone=zone_name, species=species,
                           xi_left_m=start, xi_right_m=end,
                           epsilon_dir=eps_dir, epsilon_pair=eps_pair,
                           epsilon_dir_status="ok" if eps_dir is not None else "low_denominator",
                           epsilon_pair_status="ok" if eps_pair is not None else "low_denominator",
                           activity_integral_floor=chemistry_floor,
                           concentration_integral_floor=concentration_floor,
                           omega_signed_int=zone.integrate(source, all_nodes),
                           omega_abs_int=omega_all, D_dir_int=d_all, D_pair_int=p_all,
                           c_integral_all=dc_all, c_integral_valid=dc_valid, error_integral=err,
                           E=ratio(err, dc_valid, concentration_floor),
                           E_status=("low_denominator" if dc_valid <= concentration_floor
                                     else "partial_coverage" if root_coverage < MIN_COVERAGE
                                     else "ok"),
                           c_coverage=c_coverage, length_coverage=length,
                           max_abs_error=None if imax is None else float(detail_abs_error[imax, col]),
                           max_xi_m=None if imax is None else float(x[imax]),
                           max_T_K=None if imax is None else float(temperature[imax]),
                           max_scope="none" if imax is None else "observed" if length < 1-1e-12
                           else "all",
                           local_relative_length=zone.length_coverage(sol_mask[:, col]),
                           local_relative_c_coverage=ratio(
                               zone.integrate(c, sol_mask[:, col]), dc_all
                           ),
                           epsilon_dir_length=zone.length_coverage(active_dir[:, col]),
                           epsilon_pair_length=zone.length_coverage(active_pair[:, col]),
                           epsilon_dir_turnover_coverage=ratio(
                               zone.integrate(d, active_dir[:, col]), d_all
                           ),
                           epsilon_pair_turnover_coverage=ratio(
                               zone.integrate(p, active_pair[:, col]), p_all
                           ),
                           common_length_coverage=shared_cover[0],
                           common_c_coverage=shared_cover[1],
                           common_dir_coverage=shared_cover[2],
                           common_pair_coverage=shared_cover[3],
                           common_eligible=eligible,
                           common_E=ratio(absolute_integral(delta, same), dc_common,
                                          concentration_floor),
                           common_epsilon_dir=ratio(omega_common, d_common, chemistry_floor),
                           common_epsilon_pair=ratio(omega_common, p_common, chemistry_floor),
                           sensitivity_factor=sensitivity_factor,
                           root_status_counts=json.dumps(dict(Counter(data["root_status"][inside, col]))))
                rows.append(row)
                if level == 0.10 and sensitivity_factor == 1:
                    for kind in ("dir", "pair"):
                        values = data[f"terms_{kind}"][:, ids[col], :]
                        signed = zone.integrate(values, all_nodes)
                        positive = zone.integrate(values, all_nodes, positive=True)
                        negative = zone.integrate(-values, all_nodes, positive=True)
                        for k in range(len(signed)):
                            label = f"R{k+1}" if kind == "dir" else f"R{2*k+1}/R{2*k+2}"
                            contributions.append(dict(case=case, zone=zone_name, species=species,
                                                      representation=kind, reaction=label,
                                                      signed_integral=signed[k],
                                                      production_integral=positive[k],
                                                      consumption_integral=negative[k],
                                                      production_share=ratio(positive[k], positive.sum(),
                                                                             chemistry_floor),
                                                      consumption_share=ratio(negative[k], negative.sum(),
                                                                              chemistry_floor)))
    return rows, contributions


def compare_profiles(reference, other, ids):
    x, y = reference["xi_m"], other["xi_m"]
    coordinates = np.union1d(x, y)
    coordinates = coordinates[(coordinates >= max(x[0], y[0]))
                              & (coordinates <= min(x[-1], y[-1]))]
    result = {}
    for name in ("T_K", "hrr_W_m3", "c_det"):
        a, b = reference[name], other[name]
        if a.ndim == 1:
            a, b = a[:, None], b[:, None]
            labels = [name]
        else:
            a, b = a[:, ids], b[:, ids]
            labels = RADICALS
        for label, p, q in zip(labels, a.T, b.T):
            maximum = float(np.max(np.abs(np.interp(coordinates, x, p)
                                          - np.interp(coordinates, y, q))))
            scale = float(np.ptp(p) if name == "T_K" else np.max(np.abs(p)))
            result[label] = dict(max_absolute=maximum, max_over_reference_scale=maximum / scale)
    return result


def ranking(rows):
    comparison = {}
    zones = ("preheat", "reaction", "products")
    for species in RADICALS:
        records = { (r["case"], r["zone"]): r for r in rows
                    if r["species"] == species and r["zone_level"] == 0.10 and r["zone"] in zones }
        eligible = [z for z in zones if records["fine", z]["common_eligible"]]
        stable = all(records[c, z]["common_eligible"] for c in ("base", "wide") for z in eligible)
        entry = dict(eligible_zones=eligible, comparison_ready=len(eligible) >= 2,
                     coverage_in_all_cases=stable, leaders={})
        if len(eligible) >= 2:
            for key in ("common_E", "common_epsilon_dir", "common_epsilon_pair"):
                values = {z: records["fine", z][key] for z in eligible}
                leader = max(values, key=values.get)
                leading = [leader]
                if stable:
                    delta = {z: max(abs(records[c, z][key] - values[z])
                                    for c in ("base", "wide")) for z in eligible}
                    leading = [z for z in eligible
                               if values[leader] - values[z] <= delta[leader] + delta[z]]
                entry["leaders"][key] = leading
        comparison[species] = entry
    return comparison


def plots(data, metadata, output, rows):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "axes.grid": True, "grid.alpha": 0.22})
    x = data["xi_m"] * 1000
    lo, hi = np.array(metadata["zone_edges_xi_m"]["0.1"]) * 1000
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True, layout="constrained")
    fig.suptitle("Warnatz hydrogen–air flame · φ = 0.7 · fine grid")
    for col, species in enumerate(RADICALS):
        index = list(data["species"]).index(species)
        ax, err, eps = axes[:, col]
        det = data["c_det"][:, index]
        ax.plot(x, np.where(det > 0, det, np.nan), label="Detailed", color="#174c78")
        ax.plot(x, data["c_qss"][:, col], "--", label="QSS", color="#b04027")
        ax.set_yscale("log")
        ax.set_ylim(data["polynomial_scale"][col] * 1e-9, data["polynomial_scale"][col] * 2)
        ax.set_title(species.replace("2", "₂"))
        err.plot(x, 100*data["error_over_peak"][:, col], color="#5e3a8a")
        eps.plot(x, data["epsilon_dir"][:, col], label="Directions", color="#077d80")
        eps.plot(x, data["epsilon_pair"][:, col], "--", label="Reversible pairs", color="#a06100")
        eps.set_ylim(-0.035, 1.035)
        eps.set_xlabel("Distance from peak heat release (mm)")
        for panel in (ax, err, eps):
            panel.axvspan(lo, hi, color="#f0be55", alpha=0.15, lw=0)
            panel.set_xscale("symlog", linthresh=0.25)
        eps.set_xticks([-10, -1, -0.25, 0, 0.25, 1, 10])
        eps.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    axes[0, 0].set_ylabel("Concentration (kmol/m³)")
    axes[1, 0].set_ylabel("Absolute error / peak c (%)")
    axes[2, 0].set_ylabel("Chemical residual ε")
    axes[0, 0].legend(loc="lower right", fontsize=9)
    axes[2, 0].legend(loc="upper right", fontsize=9)
    fig.savefig(output / "profiles.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, layout="constrained")
    cases = ("base", "fine", "wide")
    zones = ("preheat", "reaction", "products")
    fig.suptitle("Integrated concentration error · φ = 0.7")
    for ax, species in zip(axes, RADICALS):
        ax.set_title(species.replace("2", "₂"))
        for j, (case, color) in enumerate(zip(cases, ("#8297ad", "#174c78", "#b04027"))):
            selected = {r["zone"]: r for r in rows if r["species"] == species
                        and r["case"] == case and r["zone_level"] == 0.10}
            values = [np.nan if selected[z]["E"] is None else 100 * selected[z]["E"]
                      for z in zones]
            positions = np.arange(len(zones)) + (j-1)*0.23
            for k, (zone, pos, value) in enumerate(zip(zones, positions, values)):
                fill = color if selected[zone]["E_status"] == "ok" else "white"
                ax.plot(pos, value, "o", color=color, markerfacecolor=fill,
                        markersize=7, markeredgewidth=1.5, label=case if k == 1 else None)
        ax.set_yscale("log")
        ax.set_xlim(-0.45, 2.45)
        ax.set_xticks(range(len(zones)), ("Preheat", "Reaction", "Products"))
    axes[0].set_ylabel("E (%)")
    axes[-1].legend(title="Grid / domain", fontsize=9, loc="center right")
    fig.supxlabel("Open markers indicate partial coverage")
    fig.savefig(output / "zone_errors.png", dpi=180)
    plt.close(fig)


def analyse(mechanism, legacy, output, base_width):
    gas = ct.Solution(str(mechanism))
    kinetics = audit(gas, legacy)
    write_csv(output / "reaction_map.csv", kinetics[-1])
    cases, profiles = {}, {}
    rows, contributions = [], []
    for case in ("base", "fine", "wide"):
        flame = initial_flame(mechanism, BASE_WIDTH)
        flame.restore(output / "flames.yaml", name=case)
        profile, meta = flame_data(flame, gas, kinetics[2])
        roots, meta["polynomial_degrees"] = root_data(gas, kinetics, profile, meta["checks"])
        cases[case], profiles[case] = meta, profile
        meta["root_status_counts"] = {s: dict(Counter(profile["root_status"][:, col]))
                                      for col, s in enumerate(RADICALS)}
        write_csv(output / f"roots_{case}.csv", roots)

    fine, meta_fine = profiles["fine"], cases["fine"]
    (_, hi), _ = boundaries(fine["xi_m"], fine["hrr_W_m3"], meta_fine, 0.10)
    product_window = min(fine["xi_m"][-1] - hi, *[
        profiles[c]["xi_m"][-1] - boundaries(profiles[c]["xi_m"], profiles[c]["hrr_W_m3"],
                                             cases[c], 0.10)[0][1]
        for c in ("base", "wide")
    ])
    for case, profile in profiles.items():
        metrics, terms = make_metrics(profile, cases[case], gas, case, product_window)
        rows.extend(metrics)
        contributions.extend(terms)
        np.savez_compressed(output / f"profiles_{case}.npz", **profile)
    write_csv(output / "zones.csv", rows)
    write_csv(output / "reaction_contributions.csv", contributions)
    sensitivity_rows = []
    for factor in (0.1, 10):
        metrics, _ = make_metrics(fine.copy(), meta_fine, gas, "fine", product_window, factor)
        sensitivity_rows.extend(r for r in metrics if r["zone_level"] == 0.10)
    write_csv(output / "threshold_sensitivity.csv", sensitivity_rows)

    ids = [gas.species_index(s) for s in RADICALS]
    comparison = {}
    for case in ("base", "wide"):
        a, b = meta_fine, cases[case]
        comparison[case] = dict(
            speed_delta_fraction=float((b["speed_m_s"] - a["speed_m_s"])/a["speed_m_s"]),
            Tout_delta_K=b["T_outlet_K"] - a["T_outlet_K"],
            xi_edge_delta_m=(np.array(b["zone_edges_xi_m"]["0.1"])
                             - a["zone_edges_xi_m"]["0.1"]).tolist(),
            profiles=compare_profiles(fine, profiles[case], ids),
        )
    write_json(output / "settings.json", dict(
        mechanism=str(mechanism), mechanism_sha256=hashlib.sha256(mechanism.read_bytes()).hexdigest(),
        legacy=str(legacy), legacy_sha256=hashlib.sha256(legacy.read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        versions=dict(python=platform.python_version(), cantera=ct.__version__, numpy=np.__version__,
                      matplotlib=matplotlib.__version__),
        phi=PHI, inlet_T_K=300.0, pressure_Pa=ct.one_atm, air_O2_N2=[1, 3.76],
        transport="mixture-averaged", soret=False, energy=True,
        initial_width_m=dict(base=BASE_WIDTH, fine=base_width, wide=2*base_width),
        initial_guess=dict(base="FreeFlame equilibrium profile", fine="converged base",
                           wide="FreeFlame equilibrium profile"),
        grid_criteria=dict(base=BASE_GRID, fine=FINE_GRID, wide=FINE_GRID),
        steady_rtol_atol=STEADY, transient_rtol_atol=TRANSIENT,
        source_atol=SOURCE_ATOL, source_rtol=SOURCE_RTOL, root_rtol=ROOT_RTOL,
        concentration_roundtrip_rtol=1e-12, concentration_roundtrip_atol=1e-24,
        root_real_rtol=REAL_RTOL, root_real_reference_floor=1e-14,
        root_merge_rtol=ROOT_MERGE_RTOL, negative_concentration_atol=NEGATIVE_C_ATOL,
        activity_fraction=ACTIVITY_FRACTION, concentration_fraction=CONCENTRATION_FRACTION,
        min_coverage=MIN_COVERAGE, weak_slope=WEAK_SLOPE, zone_levels=ZONE_LEVELS,
        threshold_sensitivity_factors=[0.1, 10],
        fixed_products_length_m=product_window, cases=cases, relative_to_fine=comparison,
        common_mask_ranking=ranking(rows),
    ))
    plots(fine, meta_fine, output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Repository containing Warnatz and the legacy script")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    args = parser.parse_args()
    mechanism = args.repo.resolve() / "mechanisms/Warnatz.yaml"
    legacy = args.repo.resolve() / "tools/qss_diagnostics/qss_manual_fr.py"
    args.output.mkdir(parents=True, exist_ok=False)
    audit(ct.Solution(str(mechanism)), legacy)
    base_width = solve_flames(mechanism, args.output)
    analyse(mechanism, legacy, args.output, base_width)


if __name__ == "__main__":
    main()
