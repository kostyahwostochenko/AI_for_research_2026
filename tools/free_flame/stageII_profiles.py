"""Compare forward-only and reversible recombination on matched meshes."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from directional_check import D, load, axis, verify, profiles
from reference import PHIS, table

names = ["T", "heat", "H2", "O2", "H2O", "H", "O", "OH", "HO2"]
colors = ["#215477", "#158360", "#cb572b"]
labels = ["Warnatz", "QSS, Ω₂ с R₁₀, R₁₂, R₁₆", "QSS, Ω₂ без R₁₀, R₁₂, R₁₆"]


def run():
    plt.rcParams.update({"font.size": 9})
    main, ax = plt.subplots(4, 3, figsize=(12, 10))
    species, bx = plt.subplots(7, 3, figsize=(12, 15))
    station = []
    metrics = []
    tests = []
    for col, phi in enumerate(PHIS):
        fields = [load("tail250_full", phi)] + [
            load("tail250_" + name, phi) for name in ("both23", "forwardII")
        ]
        old, new = fields[1:]
        for tag, z in zip(("both23", "forwardII"), fields[1:]):
            tests.append(dict(phi=phi, model=tag, **verify(tag, z)))
        for z, label, color, style in zip(fields, labels, colors, ["-", "--", ":"]):
            data = profiles(z)
            x = axis(z)
            for row, k in enumerate(["T", "heat", "T", "H"]):
                y = data[k] / 1e9 if k == "heat" else data[k]
                ax[row, col].plot(x, y, style, color=color, label=label)
            for row, k in enumerate(names[2:]):
                bx[row, col].plot(x, data[k], style, color=color, label=label)
        for row, (lim, ylabel) in enumerate(
            [
                ((-0.3, 0.5), "T, K"),
                ((-0.3, 0.5), "q, ГВт/м³"),
                ((1, 50), "T, K"),
                ((1, 50), "[H], кмоль/м³"),
            ]
        ):
            a = ax[row, col]
            a.set_xlim(*lim)
            a.grid(alpha=0.22)
            if row >= 2:
                all_vals = []
                for z in fields:
                    x = axis(z)
                    y = profiles(z)["T" if row == 2 else "H"]
                    all_vals.extend(np.interp(np.linspace(*lim, 200), x, y))
                low, high = min(all_vals), max(all_vals)
                a.set_ylim(
                    max(0, low - 0.08 * (high - low)), high + 0.08 * (high - low)
                )
            if col == 0:
                a.set_ylabel(ylabel)
            if row == 0:
                a.set_title(f"φ = {phi}")
        for row, k in enumerate(names[2:]):
            a = bx[row, col]
            a.set_xscale("symlog", linthresh=0.4)
            a.set_xlim(-1, 50)
            a.grid(alpha=0.22)
            a.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
            if col == 0:
                a.set_ylabel(f"[{k}], кмоль/м³")
            if row == 0:
                a.set_title(f"φ = {phi}")
        pa, pb = profiles(old), profiles(new)
        xa, xb = axis(old), axis(new)
        for k in names:
            for pos in [0, 0.5, 1, 5, 10, 30, 50]:
                station.append(
                    dict(
                        phi=phi,
                        field=k,
                        x_mm=pos,
                        with_reverse=np.interp(pos, xa, pa[k]),
                        forward_only=np.interp(pos, xb, pb[k]),
                    )
                )
            delta = np.interp(xa, xb, pb[k]) - pa[k]
            front = (xa >= -0.25) & (xa <= 0.5)
            metrics.append(
                dict(
                    phi=phi,
                    field=k,
                    front_abs=max(abs(delta[front])),
                    front_over_peak=max(abs(delta[front])) / max(abs(pa[k])),
                    old_exit=pa[k][-1],
                    new_exit=pb[k][-1],
                )
            )
    for fig, axes, name in [
        (main, ax, "stageII_flame"),
        (species, bx, "stageII_species"),
    ]:
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3)
        fig.supxlabel("x − x(T = 1000 K), мм")
        fig.tight_layout(rect=[0, 0.01, 1, 0.965])
        fig.savefig(D / (name + ".png"), dpi=135)
        plt.close(fig)
    for name, rows in [
        ("stageII_stations", station),
        ("stageII_metrics", metrics),
        ("stageII_verify", tests),
    ]:
        table(D / (name + ".csv"), rows)


if __name__ == "__main__":
    run()
