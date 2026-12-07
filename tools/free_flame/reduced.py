"""Steady QSS FreeFlame. Dropped pairs use original odd forward IDs.
Example: python reduced.py --drop 13 --tag no13
"""

import argparse
import json
from functools import lru_cache
import cantera as ct
import numpy as np
from numba import njit
from reference import MECH, OUT, PHIS, inlet, table

BULK = ["N2", "H", "H2", "H2O", "O2"]
FAST = ["O", "OH", "HO2"]
# The non-peroxide mechanism is at most quadratic in the fast concentrations.
POWERS = [
    (0, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (2, 0, 0),
    (1, 1, 0),
    (0, 2, 0),
    (0, 0, 1),
    (1, 0, 1),
    (0, 1, 1),
]


@njit
def balance(poly, o, oh):
    base = (
        poly[:, 0]
        + o * (poly[:, 1] + o * poly[:, 3] + oh * poly[:, 4])
        + oh * (poly[:, 2] + oh * poly[:, 5])
    )
    slope = poly[:, 6] + o * poly[:, 7] + oh * poly[:, 8]
    # HO2 enters linearly when third bodies are evaluated on the carrier gas.
    b = -base[2] / slope[2] if slope[2] < 0 else 0.0
    v = np.array([1.0, o, oh, o * o, o * oh, oh * oh, b, o * b, oh * b])
    s = poly @ v
    do = poly[:, 1] + 2 * o * poly[:, 3] + oh * poly[:, 4] + b * poly[:, 7]
    dh = poly[:, 2] + o * poly[:, 4] + 2 * oh * poly[:, 5] + b * poly[:, 8]
    if slope[2] < 0:
        do -= slope * (do[2] / slope[2])
        dh -= slope * (dh[2] / slope[2])
    return s, do, dh, v


@njit
def local(k, c, fast_col, bulk_pow, eff, nu):
    # Build each directional rate as coefficient times a fast-species monomial.
    coeff = np.zeros((nu.shape[1], 9))
    for j in range(nu.shape[1]):
        collider = np.dot(eff[j], c) if eff[j, 0] >= 0 else 1.0
        for d in range(2):
            factor = k[d, j] * collider
            for i in range(len(c)):
                factor *= c[i] ** bulk_pow[d, j, i]
            coeff[j, fast_col[d, j]] += factor if d == 0 else -factor
    return polynomial_root(nu, coeff)


@njit
def polynomial_root(nu, coeff):
    poly = nu @ coeff
    o = oh = 0.0
    for it in range(100):
        s, do, dh, v = balance(poly, o, oh)
        scale = np.abs(nu) @ (np.abs(coeff) @ v)
        if np.max(np.abs(s) / (scale + 1e-28)) < 2e-10:
            return coeff @ v, v[1], v[2], v[6]
        det = do[0] * dh[1] - do[1] * dh[0]
        if det == 0:
            break
        a = (-s[0] * dh[1] + s[1] * dh[0]) / det
        b = (-do[0] * s[1] + do[1] * s[0]) / det
        step = 1.0
        if a < 0 and o > 0:
            step = min(step, -0.9 * o / a)
        if b < 0 and oh > 0:
            step = min(step, -0.9 * oh / b)
        o = max(0.0, o + step * a)
        oh = max(0.0, oh + step * b)
    raise ValueError("QSS root failed")


class Chemistry:
    def __init__(self, dropped):
        self.dropped = list(dropped)
        g = self.g = ct.Solution(MECH)
        ids = [
            2 * j + 1
            for j, r in enumerate(g.reactions())
            if "H2O2" not in (r.reactants | r.products)
        ]
        if not set(dropped) <= set(ids):
            raise ValueError("Unknown non-peroxide reaction ID")
        self.idx = np.array([(i - 1) // 2 for i in ids if i not in dropped])
        self.ids = np.array(ids)[~np.isin(ids, dropped)]
        rows = [g.species_index(s) for s in FAST]
        self.nu = np.ascontiguousarray(
            (g.product_stoich_coeffs - g.reactant_stoich_coeffs)[rows][:, self.idx]
        )
        self.eff = np.full((len(self.idx), len(BULK)), -1.0)
        self.fc = np.empty((2, len(self.idx)), dtype=np.int64)
        self.bp = np.empty((2, len(self.idx), len(BULK)), dtype=np.int64)
        for j, i in enumerate(self.idx):
            r = g.reaction(i)
            if r.third_body:
                self.eff[j] = [r.third_body.efficiency(s) for s in BULK]
            for d, side in enumerate([r.reactants, r.products]):
                self.fc[d, j] = POWERS.index(tuple(side.get(s, 0) for s in FAST))
                self.bp[d, j] = [side.get(s, 0) for s in BULK]
        stoich = g.product_stoich_coeffs - g.reactant_stoich_coeffs
        self.branch = -stoich[g.species_index("O2"), self.idx]
        self.recomb = self.branch - 0.5 * stoich[g.species_index("H"), self.idx]

    @lru_cache(maxsize=4096)
    def constants(self, T):
        self.g.TP = T, ct.one_atm
        return np.stack(
            (
                self.g.forward_rate_constants[self.idx],
                self.g.reverse_rate_constants[self.idx],
            )
        )

    def evaluate(self, T, c):
        rates, o, oh, b = local(
            self.constants(T), np.maximum(c, 0.0), self.fc, self.bp, self.eff, self.nu
        )
        return self.branch @ rates, self.recomb @ rates, np.array([o, oh, b])


class StageData(ct.ExtensibleRateData):
    def update(self, gas):
        self.temperature = gas.T
        self.concentrations = gas.concentrations
        self.values = None
        return True


@ct.extension(name="qss-stage", data=StageData)
class StageRate(ct.ExtensibleRate):
    def set_parameters(self, node, units):
        self.channel = node["channel"]
        if "direction-mask" in node:
            from directional_model import DirectionalChemistry

            self.chem = DirectionalChemistry(json.loads(node["direction-mask"]))
        else:
            self.chem = Chemistry(tuple(node.get("dropped", [])))

    def get_parameters(self, node):
        node["channel"] = self.channel
        node["dropped"] = self.chem.dropped
        if hasattr(self.chem, "config"):

            node["direction-mask"] = json.dumps(self.chem.config)

    def eval(self, data):
        if data.values is None:
            branching, recombination, _ = self.chem.evaluate(
                data.temperature, data.concentrations
            )
            data.values = (branching, -branching, recombination, -recombination)
        return max(0.0, data.values[self.channel])


def carrier(chem):
    ref = ct.Solution(MECH)
    reactions = []
    for channel, equation in enumerate(
        [
            "3 H2 + O2 => 2 H + 2 H2O",
            "2 H + 2 H2O => 3 H2 + O2",
            "2 H => H2",
            "H2 => 2 H",
        ]
    ):
        rate = StageRate()
        rate.channel = channel
        rate.chem = chem
        r = ct.Reaction(equation=equation, rate=rate)
        r.orders = {s: 0.0 for s in r.reactants}
        reactions.append(r)
    return ct.Solution(
        thermo="ideal-gas",
        kinetics="gas",
        transport_model="mixture-averaged",
        species=[ref.species(s) for s in BULK],
        reactions=reactions,
    )


def solve(phi, tag, chem, independent=False, h_atol=None, destination=OUT):
    g = carrier(chem)
    inlet(g, phi)
    if independent:
        f = ct.FreeFlame(g, width=0.04)
    else:
        ref = np.load(OUT / f"full_{phi}.npz")
        f = ct.FreeFlame(g, grid=ref["x"])
        f.set_initial_guess()
        xx = ref["x"] / ref["x"][-1]
        f.flame.set_profile("T", xx, ref["T"])
        f.flame.set_profile("velocity", xx, ref["u"])
        y = ref["Y"][[list(ref["names"]).index(s) for s in BULK]]
        y = y / y.sum(axis=0)
        for s, v in zip(BULK, y):
            f.flame.set_profile(s, xx, v)
    if h_atol is not None:
        f.flame.set_steady_tolerances(H=(1e-7, h_atol))
        f.flame.set_transient_tolerances(H=(1e-6, h_atol))
    f.set_refine_criteria(ratio=3, slope=0.07, curve=0.12)
    f.solve(loglevel=0, auto=independent)
    coarse = f.velocity[0]
    f.set_refine_criteria(ratio=3, slope=0.018, curve=0.032)
    f.solve(loglevel=0)
    rad = []
    stages = []
    for i in range(len(f.grid)):
        g.TPY = f.T[i], ct.one_atm, f.Y[:, i]
        a, b, v = chem.evaluate(g.T, g.concentrations)
        rad.append(v)
        stages.append([a, b])
    np.savez_compressed(
        destination / f"{tag}_{phi}.npz",
        x=f.grid,
        T=f.T,
        Y=f.Y,
        u=f.velocity,
        heat=f.heat_release_rate,
        rho=f.density,
        names=BULK,
        fast=FAST,
        Cfast=np.array(rad).T,
        stages=np.array(stages).T,
        active=chem.ids,
        **(
            {"directional_config": json.dumps(chem.config)}
            if hasattr(chem, "config")
            else {}
        ),
    )
    return dict(
        phi=phi,
        Su=f.velocity[0],
        Su_coarse=coarse,
        Tout=f.T[-1],
        peak_heat=max(f.heat_release_rate),
        nodes=len(f.grid),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--drop", type=int, nargs="*", default=[])
    p.add_argument("--tag", default="qss")
    p.add_argument("--phi", nargs="+", type=float, default=PHIS)
    p.add_argument(
        "--independent",
        action="store_true",
        help="Start without a detailed flame profile",
    )
    args = p.parse_args()
    if args.tag == "full":
        p.error("reserved tag")
    chem = Chemistry(args.drop)
    rows = []
    for phi in args.phi:
        rows.append(solve(phi, args.tag, chem, args.independent))
        print(rows[-1], flush=True)
    table(args.tag + "_summary.csv", rows)
