"""Reference flames and signed reaction-rate budgets. Run in any working directory."""

from pathlib import Path
import csv
import cantera as ct
import numpy as np

OUT = Path(__file__).resolve().parent
MECH = str(OUT / "Warnatz.yaml")
PHIS = (0.7, 1.0, 1.5)


def inlet(g, phi):
    g.TP = 298.0, ct.one_atm
    g.set_equivalence_ratio(phi, "H2", {"O2": 1, "N2": 3.76})


def table(path, rows):
    with (OUT / path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def reference(phis=PHIS):
    budgets, summary = [], []
    for phi in phis:
        g = ct.Solution(MECH)
        inlet(g, phi)
        f = ct.FreeFlame(g, width=0.04)
        f.set_refine_criteria(ratio=3, slope=0.035, curve=0.06)
        f.solve(loglevel=0, auto=True)
        coarse = f.velocity[0]
        f.set_refine_criteria(ratio=3, slope=0.018, curve=0.032)
        f.solve(loglevel=0)
        x = f.grid
        rf, rb = f.forward_rates_of_progress, f.reverse_rates_of_progress
        rates = rf - rb
        nu = g.product_stoich_coeffs - g.reactant_stoich_coeffs
        assert np.allclose(nu @ rates, f.net_production_rates, atol=1e-8)
        np.savez_compressed(
            OUT / f"full_{phi}.npz",
            x=x,
            T=f.T,
            Y=f.Y,
            u=f.velocity,
            heat=f.heat_release_rate,
            rf=rf,
            rb=rb,
            names=g.species_names,
        )
        for k, name in enumerate(g.species_names + ["heat"]):
            contrib = (
                nu[k, :, None] * rates if name != "heat" else f.heat_production_rates
            )
            area = np.trapz(abs(contrib), x)
            for j, a in enumerate(area):
                budgets.append(
                    dict(
                        phi=phi,
                        species=name,
                        id=2 * j + 1,
                        equation=g.reaction_equations()[j],
                        abs_integral=a,
                        share=a / area.sum() if area.sum() else 0.0,
                        positive_integral=np.trapz(contrib[j].clip(min=0), x),
                        negative_integral=np.trapz((-contrib[j]).clip(min=0), x),
                        peak_abs=max(abs(contrib[j])),
                    )
                )
        summary.append(
            dict(
                phi=phi,
                Su=f.velocity[0],
                Su_coarse=coarse,
                Tout=f.T[-1],
                peak_heat=max(f.heat_release_rate),
                nodes=len(x),
            )
        )
        print(summary[-1], flush=True)
    table("budgets.csv", budgets)
    table("full_summary.csv", summary)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--phi", nargs="+", type=float, default=PHIS)
    reference(parser.parse_args().phi)
