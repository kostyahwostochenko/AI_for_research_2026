"""Burner inlet, chemical model and adiabatic reference flux (SI)."""

import json
from dataclasses import dataclass
from pathlib import Path

import cantera as ct

ROOT = Path(__file__).resolve().parent
MECH = str(ROOT / "Warnatz.yaml")


@dataclass(frozen=True)
class Conditions:
    temperature: float = 298.0
    pressure: float = ct.one_atm
    nitrogen: float = 3.76  # inlet N2/O2 molar ratio


def parameters(model):
    if model == "full":
        return None
    path = Path(model)
    if not path.is_file():
        path = ROOT / "directional" / (model + ".json")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def make_gas(model, phi, mechanism, conditions):
    from directional_model import DirectionalChemistry
    from reduced import carrier

    cfg = parameters(model)
    if cfg is None:
        gas = ct.Solution(mechanism)
    else:
        chem = DirectionalChemistry(cfg, mechanism)
        chem.pressure = conditions.pressure
        gas = carrier(chem)
    gas.TP = conditions.temperature, conditions.pressure
    gas.set_equivalence_ratio(phi, "H2", {"O2": 1.0, "N2": conditions.nitrogen})
    return gas


def adiabatic(model, phi, mechanism, conditions):
    gas = make_gas(model, phi, mechanism, conditions)
    rho = gas.density
    flame = ct.FreeFlame(gas, width=0.04)
    flame.set_refine_criteria(ratio=3, slope=0.035, curve=0.06)
    flame.solve(loglevel=0, auto=True)
    coarse = rho * flame.velocity[0]
    flame.set_refine_criteria(ratio=3, slope=0.014, curve=0.025)
    flame.solve(loglevel=0)
    return rho * flame.velocity[0], coarse
