"""Ablation control, independent source checks, paired profiles and rate budgets."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cantera as ct
from reference import MECH, OUT, PHIS, inlet, table
from reduced import BULK, FAST


def peroxide_control(phi):
    src = ct.Solution(MECH)
    g = ct.Solution(
        thermo="ideal-gas",
        kinetics="gas",
        transport_model="mixture-averaged",
        species=[s for s in src.species() if s.name != "H2O2"],
        reactions=[
            r for r in src.reactions() if "H2O2" not in (r.reactants | r.products)
        ],
    )
    inlet(g, phi)
    f = ct.FreeFlame(g, width=0.04)
    f.set_refine_criteria(ratio=3, slope=0.035, curve=0.06)
    f.solve(loglevel=0, auto=True)
    f.set_refine_criteria(ratio=3, slope=0.018, curve=0.032)
    f.solve(loglevel=0)
    return dict(
        phi=phi, Su=f.velocity[0], Tout=f.T[-1], peak_heat=max(f.heat_release_rate)
    )


def verify(z):
    g = ct.Solution(MECH)
    W = g.molecular_weights
    bulk = [g.species_index(k) for k in BULK]
    fast = [g.species_index(k) for k in FAST]
    idx = (z["active"] - 1) // 2
    nu = (g.product_stoich_coeffs - g.reactant_stoich_coeffs)[:, idx]
    basis = np.zeros((g.n_species, 2))
    basis[bulk] = [[0, 0], [2, -2], [-3, 1], [2, 0], [-1, 0]]
    err = heat_err = 0.0
    for j, T in enumerate(z["T"]):
        c = np.zeros(g.n_species)
        c[bulk] = np.maximum(0, z["Y"][:, j]) * z["rho"][j] / W[bulk]
        c[fast] = z["Cfast"][:, j]
        g.TPX = T, c.sum() * ct.gas_constant * T, c
        rop = g.net_rates_of_progress[idx]
        gross = (g.forward_rates_of_progress + g.reverse_rates_of_progress)[idx]
        for i, k in enumerate(idx):
            tb = g.reaction(k).third_body
            if tb:
                fac = (
                    sum(c[l] * tb.efficiency(g.species_names[l]) for l in bulk)
                    / g.third_body_concentrations[k]
                )
                rop[i] *= fac
                gross[i] *= fac
        predicted = basis @ z["stages"][:, j]
        err = max(
            err, np.max(abs(nu @ rop - predicted)) / (1e-16 + np.max(abs(nu) @ gross))
        )
        heat_err = max(
            heat_err, abs(z["heat"][j] + g.partial_molar_enthalpies @ predicted)
        )
    assert err < 1e-7 and heat_err / max(z["heat"]) < 1e-8, (err, heat_err)
    return err, heat_err / max(z["heat"])


def profiles(z):
    g = ct.Solution(MECH)
    names = list(z["names"])
    w = np.array([g.molecular_weights[g.species_index(k)] for k in names])
    C = z["Y"] / w[:, None]
    C = C / C.sum(axis=0) * ct.one_atm / (ct.gas_constant * z["T"])
    d = dict(zip(names, C))
    if "Cfast" in z:
        d.update(dict(zip(FAST, z["Cfast"])))
        d["H2O2"] = np.zeros_like(z["T"])
    return {"T": z["T"], "heat": z["heat"], **d}


def plot_rates(f, phi):
    g = ct.Solution(MECH)
    x = 1000 * (f["x"] - np.interp(1000, f["T"], f["x"]))
    fig, axes = plt.subplots(5, 4, figsize=(14, 12), sharex=True)
    for j, (rf, rb) in enumerate(zip(f["rf"], f["rb"])):
        ax = axes.flat[j]
        for rate, label, style in [
            (rf, "forward", "-"),
            (rb, "reverse", "--"),
            (rf - rb, "net", ":"),
        ]:
            ax.plot(x, rate, style, label=label, linewidth=1.25)
        ax.set_yscale("symlog", linthresh=max(max(rf), max(rb)) * 1e-3)
        ax.set_xlim(-1, 2)
        ax.set_title(f"{2*j+1}/{2*j+2}  {g.reaction_equations()[j]}", fontsize=9)
        ax.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
    fig.supxlabel("x − x(T=1000 K), mm")
    fig.supylabel("rate of progress, kmol/(m³ s)")
    fig.suptitle(f"Warnatz, φ = {phi}")
    fig.tight_layout()
    fig.savefig(OUT / f"rates_{phi}.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    metrics = []
    checks = []
    directions = []
    controls = []
    names = ["T", "heat", "H2", "O2", "H2O", "H", "O", "OH", "HO2", "H2O2", "N2"]
    fig, axes = plt.subplots(len(names), 3, figsize=(12, 23), sharex="col")
    stages_fig, stage_axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for col, phi in enumerate(PHIS):
        controls.append(peroxide_control(phi))
        f = np.load(OUT / f"full_{phi}.npz")
        plot_rates(f, phi)
        axis = lambda z: 1000 * (z["x"] - np.interp(1000, z["T"], z["x"]))
        for j, (a, b) in enumerate(zip(f["rf"], f["rb"])):
            directions.append(
                dict(
                    phi=phi,
                    forward_id=2 * j + 1,
                    reverse_id=2 * j + 2,
                    forward_integral=np.trapz(a, f["x"]),
                    reverse_integral=np.trapz(b, f["x"]),
                    net_integral=np.trapz(a - b, f["x"]),
                    abs_net_integral=np.trapz(abs(a - b), f["x"]),
                    peak_forward=max(a),
                    peak_reverse=max(b),
                )
            )
        for tag in ("qss", "qss12"):
            z = np.load(OUT / f"{tag}_{phi}.npz")
            err, herr = verify(z)
            checks.append(
                dict(phi=phi, model=tag, source_residual=err, heat_residual=herr)
            )
            a, b = profiles(f), profiles(z)
            for row, k in enumerate(names):
                xx = axis(f)
                yy = np.interp(xx, axis(z), b[k])
                metrics.append(
                    dict(
                        phi=phi,
                        model=tag,
                        field=k,
                        full_max=max(a[k]),
                        model_max=max(b[k]),
                        max_abs_error=max(abs(yy - a[k])),
                        max_error_over_ref_peak=max(abs(yy - a[k])) / max(abs(a[k])),
                    )
                )
                if tag == "qss12":
                    ax = axes[row, col]
                    for data, grid, label, style in [
                        (a, xx, "Warnatz", "-"),
                        (b, axis(z), "QSS-12", "--"),
                    ]:
                        ax.plot(grid, data[k], style, label=label)
                    ax.set_xlim(-1, 2)
                    ax.ticklabel_format(style="sci", scilimits=(-2, 3), axis="y")
                    ax.grid(alpha=0.2)
                    if col == 0:
                        ax.set_ylabel(
                            k + {"T": ", K", "heat": ", W/m³"}.get(k, ", kmol/m³")
                        )
                    if row == 0:
                        ax.set_title(f"φ = {phi}")
                        ax.legend()
                    if row == len(names) - 1:
                        ax.set_xlabel("x − x(T=1000 K), mm")
            if tag == "qss12":
                g = ct.Solution(MECH)
                dh = []
                for T in z["T"]:
                    g.TP = T, ct.one_atm
                    h = dict(zip(g.species_names, g.partial_molar_enthalpies))
                    dh.append(
                        [
                            2 * h["H"] + 2 * h["H2O"] - 3 * h["H2"] - h["O2"],
                            h["H2"] - 2 * h["H"],
                        ]
                    )
                for row, data in enumerate(
                    [z["stages"], -np.array(dh).T * z["stages"]]
                ):
                    ax = stage_axes[row, col]
                    for v, label in zip(data, ["I", "II"]):
                        ax.plot(axis(z), v, label=label)
                    if row:
                        ax.plot(axis(z), z["heat"], ":", label="sum")
                    ax.grid(alpha=0.2)
                    ax.legend()
                    ax.set_xlim(-0.5, 1.5)
                    if not row:
                        ax.set_title(f"φ = {phi}")
                    if col == 0:
                        ax.set_ylabel(["kmol/(m³ s)", "W/m³"][row])
                    if row:
                        ax.set_xlabel("x − x(T=1000 K), mm")
    for figure, name in [(fig, "profiles"), (stages_fig, "stages")]:
        figure.tight_layout()
        figure.savefig(OUT / (name + ".png"), dpi=145)
        plt.close(figure)
    table("control.csv", controls)
    table("profile_errors.csv", metrics)
    table("verification.csv", checks)
    table("directions.csv", directions)
