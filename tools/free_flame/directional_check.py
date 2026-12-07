"""Build diagnostics against independent Cantera elementary rates and plots."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cantera as ct
import json
from reference import OUT, MECH, PHIS
from directional_model import RESULTS as D, FAST, BULK, DirectionalChemistry
from compare import profiles


def axis(z):
    return 1000 * (z["x"] - np.interp(1000, z["T"], z["x"]))


def load(tag, p):
    folder = OUT if tag in ("qss12", "full", "independent") else D
    return dict(np.load(folder / f"{tag}_{p}.npz"))


g = ct.Solution(MECH)
W = g.molecular_weights
bulk = [g.species_index(s) for s in BULK]
fast = [g.species_index(s) for s in FAST]


def yho(z):
    if "Cfast" not in z:
        return z["Y"][g.species_index("HO2")]
    return W[fast[2]] * z["Cfast"][2] / (z["rho"] + W[fast] @ z["Cfast"])


def verify(tag, z):
    model = DirectionalChemistry(json.loads((D / f"{tag}.json").read_text()))
    nx = len(z["x"])
    residual = np.zeros(3)
    stage_err = 0.0
    for j, T in enumerate(z["T"]):
        c = np.zeros(g.n_species)
        c[bulk] = np.maximum(0, z["Y"][:, j]) * z["rho"][j] / W[bulk]
        c[fast] = z["Cfast"][:, j]
        g.TPX = T, c.sum() * ct.gas_constant * T, c
        rr = np.array(
            [g.forward_rates_of_progress[:13], g.reverse_rates_of_progress[:13]]
        ).T.copy()
        for n in [4, 5, 6, 7]:
            tb = g.reaction(n).third_body
            frac = (
                sum(c[i] * tb.efficiency(g.species_names[i]) for i in bulk)
                / g.third_body_concentrations[n]
            )
            rr[n] *= frac
        rr = rr.flatten()
        residual = np.maximum(
            residual, abs(model.mask @ rr) / (abs(model.mask) @ rr + 1e-24)
        )
        stage_err = max(
            stage_err,
            max(
                abs(model.stage @ rr - z["stages"][:, j])
                / (abs(model.stage) @ rr + 1e-24)
            ),
        )
    return dict(
        nodes=nx, O=residual[0], OH=residual[1], HO2=residual[2], stages=stage_err
    )


def diagnostics():
    species = []
    field = []
    checks = []
    interfaces = []
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    fig2, axs = plt.subplots(3, 3, figsize=(12, 8))
    for col, p in enumerate(PHIS):
        full = load("full", p)
        x = full["x"]
        nu = g.product_stoich_coeffs - g.reactant_stoich_coeffs
        nu = np.repeat(nu, 2, axis=1)
        nu[:, 1::2] *= -1
        rates = np.stack((full["rf"], full["rb"]), axis=1).reshape(38, -1)
        for region, inds in [
            ("whole", np.ones(len(x), bool)),
            ("front", full["heat"] >= 0.05 * max(full["heat"])),
        ]:
            for k, s in enumerate(g.species_names):
                v = nu[k, :, None] * rates[:, inds]
                for side, positive in [
                    ("production", v.clip(min=0)),
                    ("loss", (-v).clip(min=0)),
                ]:
                    area = np.trapz(positive, x[inds])
                    total = area.sum()
                    for j, m in enumerate(area):
                        species.append(
                            dict(
                                phi=p,
                                region=region,
                                species=s,
                                sign=side,
                                direction=j + 1,
                                integral=m,
                                share=m / total if total else 0,
                            )
                        )
        a, b = load("user", p), load("user_no78O", p)
        cv = a["Cfast"][0]
        aligned = np.interp(axis(a), axis(b), b["Cfast"][0])
        field.append(
            dict(
                phi=p,
                delta_speed_percent=100 * (b["u"][0] / a["u"][0] - 1),
                delta_peak_O_percent=100 * (max(b["Cfast"][0]) / max(cv) - 1),
                O_profile_percent=100 * max(abs(aligned - cv)) / max(cv),
                delta_peak_heat_percent=100 * (max(b["heat"]) / max(a["heat"]) - 1),
            )
        )
        for tag in ("user", "both23", "user_no78O", "small"):
            checks.append(dict(phi=p, model=tag, **verify(tag, load(tag, p))))
        for tag, color, label in [
            ("full", "#1d5572", "Warnatz"),
            ("qss12", "#d47b39", "прежняя QSS-12"),
            ("independent", "#8f6995", "QSS-12, другой старт"),
            ("user", "#238361", "ваш набор"),
        ]:
            z = load(tag, p)
            xx = axis(z)
            ax = axes[0, col]
            ax.plot(xx, yho(z), label=label, c=color, lw=1.7)
            if tag != "full":
                axes[1, col].plot(xx, z["Y"][1], c=color, lw=1.5)
            pos = np.argmin(abs(xx + 1))
            if tag != "full":
                interfaces.append(
                    dict(
                        phi=p,
                        model=tag,
                        x_mm=xx[pos],
                        YH=z["Y"][1, pos],
                        CHO2=z["Cfast"][2, pos],
                        YHO2=yho(z)[pos],
                    )
                )
        for ax in axes[:, col]:
            ax.grid(alpha=0.25)
            ax.set_xlim(-1.7, 0)
        axes[0, col].set_title(f"φ = {p}")
        axes[1, col].set_yscale("symlog", linthresh=1e-18)
        axes[1, col].set_ylim(-1e-8, 1e-4)
        axes[1, col].set_xlabel("x − x(T=1000 K), мм")
        for tag, style, label in [
            ("full", "-", "Warnatz"),
            ("user", "--", "ваш набор"),
            ("user_no78O", ":", "O без 7, 8"),
            ("both23", "-.", "с R23"),
        ]:
            z = load(tag, p)
            for row, k in enumerate(["O", "OH", "heat"]):
                ax = axs[row, col]
                ax.plot(axis(z), profiles(z)[k], style, label=label)
                ax.grid(alpha=0.15)
                ax.set_xlim(-0.5, 1.0)
                if row == 0:
                    ax.set_title(f"φ = {p}")
                if col == 0:
                    ax.set_ylabel("q, Вт/м³" if k == "heat" else k + ", кмоль/м³")
                if row == 2:
                    ax.set_xlabel("x − x(T=1000 K), мм")
    axes[0, 0].set_ylabel("Массовая доля HO₂")
    axes[1, 0].set_ylabel("Массовая доля H")
    axes[0, 0].legend(fontsize=8)
    axs[0, 0].legend(fontsize=8)
    for graphic, file in [(fig, "cold.png"), (fig2, "variants.png")]:
        graphic.tight_layout()
        graphic.savefig(D / file, dpi=145)
        plt.close(graphic)
    for file, rows in [
        ("species_directions", species),
        ("omit_O78", field),
        ("validation", checks),
        ("cold_nodes", interfaces),
    ]:
        pd.DataFrame(rows).to_csv(D / (file + ".csv"), index=False)


if __name__ == "__main__":
    diagnostics()
