"""Verify the stored case inventory, integrated errors and Jacobian diagnostics."""

import csv
import json
from pathlib import Path
import sys

import cantera as ct
import numpy as np

from qss_joint import (HERE, SERIES, control, hypothesis, read_json, require, series, sha)


def clipped_integral(x, y, valid, left, right, absolute=False):
    values = []
    for i, (a, b) in enumerate(zip(x[:-1], x[1:])):
        a, b = max(a, left), min(b, right)
        if a >= b or not (valid[i] and valid[i + 1]):
            continue
        p, q = np.interp([a, b], x[i:i+2], y[i:i+2])
        if absolute and p * q < 0:
            values.append((p * p + q * q) / (abs(p) + abs(q)) * (b - a) / 2)
        elif absolute:
            values.append((abs(p) + abs(q)) * (b - a) / 2)
        else:
            values.append((p + q) * (b - a) / 2)
    return sum(values)


def verify_jacobian(gas, data, indices, node):
    concentration = data["c_det_all"][node].copy()
    concentration[indices] = data["c_joint"][node]
    analytic = data["jacobian_s_1"][node]
    finite = np.zeros_like(analytic)
    for col, species in enumerate(indices):
        step = concentration[species] * 1e-4
        plus, minus = concentration.copy(), concentration.copy()
        plus[species] += step
        minus[species] -= step
        control.set_concentrations(gas, data["T_K"][node], plus)
        upper = gas.net_production_rates[indices]
        control.set_concentrations(gas, data["T_K"][node], minus)
        lower = gas.net_production_rates[indices]
        finite[:, col] = (upper - lower) / (2 * step)
    weighted = concentration[indices]
    scale = np.linalg.norm(analytic * weighted)
    discrepancy = np.linalg.norm((finite - analytic) * weighted) / scale
    require(discrepancy < 1e-6, f"Cantera finite-difference Jacobian mismatch at node {node}")
    return discrepancy


def main(repo):
    mechanism = repo / "mechanisms/Warnatz.yaml"
    gas = ct.Solution(str(mechanism))
    audit = read_json(HERE / "audit.json")
    require(sha(mechanism) == audit["input_sha256"][mechanism.name], "Mechanism hash mismatch")
    require(audit["pilot_passed"] and audit["scalar_pilot"]["status"] == "passed", "Missing pilot gate")
    require(sha(repo / "tools/qss_diagnostics/qss_manual_fr.py") ==
            audit["input_sha256"]["qss_manual_fr.py"], "Legacy source hash mismatch")
    source = SERIES / "results"
    expected = {(phi, case) for phi in series.PHIS for case in ("main", "wider_extra", "wider_velocity")
                if (series.case_directory(source, phi, case) / "profiles.npz").exists()}
    require(set(audit["cases"]) == {f"{phi:.1f}/{case}" for phi, case in expected},
            "Missing saved-grid cases")
    with (HERE / "joint_zones.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in ("phi", "level", "left_m", "right_m", "delta_E_pp"):
            row[key] = float(row[key]) if row[key] else None
    require(len(rows) == len(expected) * 27, "Incomplete sensitivity matrix")
    actual_keys = {(r["phi"], r["case"], r["level"], r["zone"], r["species"]) for r in rows}
    expected_keys = {(phi, case, level, zone, species) for phi, case in expected
                     for level in control.ZONE_LEVELS for zone in series.MAIN_ZONES
                     for species in control.RADICALS}
    require(actual_keys == expected_keys, "Missing or unexpected row keys")
    with (HERE / "joint_zones_main.csv").open(newline="", encoding="utf-8") as file:
        primary = list(csv.DictReader(file))
    require(len(primary) == 63 and all(r["case"] == "main" and float(r["level"]) == 0.1
                                      for r in primary), "Invalid primary matrix")
    verification = dict(cases=len(expected), primary_rows=len(primary), total_rows=len(rows),
                        jacobian_nodes=0, max_jacobian_discrepancy=0.0, max_delta_discrepancy_pp=0.0)
    indices = [gas.species_index(s) for s in control.RADICALS]
    for phi, case in sorted(expected):
        folder = series.case_directory(source, phi, case)
        report = audit["cases"][f"{phi:.1f}/{case}"]
        require(all(sha(folder / key) == value for key, value in report["input_sha256"].items()),
                f"Input archive changed: {phi}/{case}")
        with np.load(HERE / "joint_profiles" / f"phi_{phi:.1f}_{case}.npz") as stored:
            data = dict(stored)
        ok = data["joint_status"] == "ok"
        require(np.array_equal(ok, np.all(np.isfinite(data["c_joint"]), axis=1)),
                "Joint acceptance mask mismatch")
        require(np.all(data["c_joint"][ok] > 0) and
                np.all(abs(data["residual"][ok]) <= data["tolerance"][ok]) and
                np.all(data["singular_values"][ok, -1] >= control.WEAK_SLOPE) and
                np.all(data["eigenvalues_s_1"][ok].real < 0), "Invalid accepted root diagnostics")
        x = data["xi_m"]
        valid_nodes = np.flatnonzero(ok)
        for target in (-0.00015, 0.0, 0.002):
            node = valid_nodes[np.argmin(abs(x[valid_nodes] - target))]
            discrepancy = verify_jacobian(gas, data, indices, node)
            verification["jacobian_nodes"] += 1
            verification["max_jacobian_discrepancy"] = max(verification["max_jacobian_discrepancy"],
                                                          discrepancy)
        for row in (r for r in rows if (r["phi"], r["case"]) == (phi, case)):
            col = control.RADICALS.index(row["species"])
            det, ind, joint = (data[key][:, col] for key in ("c_det", "c_ind", "c_joint"))
            valid = np.isfinite(ind) & np.isfinite(joint)
            a, b = row["left_m"], row["right_m"]
            denominator = clipped_integral(x, det, valid, a, b)
            total = clipped_integral(x, det, np.ones(len(x), dtype=bool), a, b)
            np.testing.assert_allclose(denominator, float(row["integral_covered"]), rtol=1e-11)
            np.testing.assert_allclose(denominator / total, float(row["coverage_concentration"]),
                                       rtol=1e-11)
            if row["delta_E_pp"] is None:
                require(denominator <= float(row["integral_floor"]), "Missing above-floor value")
                continue
            independent = [100 * clipped_integral(x, v, valid, a, b, absolute=True) / denominator
                           for v in (ind - det, joint - det, joint - ind)]
            reference = [float(row[key]) for key in ("E_ind_pct", "E_joint_pct", "profile_shift_pct")]
            np.testing.assert_allclose(independent, reference, rtol=1e-10, atol=1e-11)
            delta = independent[1] - independent[0]
            np.testing.assert_allclose(delta, row["delta_E_pp"], rtol=1e-10, atol=1e-11)
            verification["max_delta_discrepancy_pp"] = max(verification["max_delta_discrepancy_pp"],
                                                           abs(delta - row["delta_E_pp"]))
    verdict = hypothesis(rows)
    require(verdict == read_json(HERE / "hypothesis_g1.json"), "G1 decision table mismatch")
    verification.update(verdict=verdict["verdict"], status="passed")
    control.write_json(HERE / "verification.json", verification)
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
