"""Plot the saved QSS profiles without running the flame solver."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qss_series import MAIN_ZONES, PHIS, case_directory

RADICALS = ("O", "OH", "HO₂")
ZONE_NAMES = ("Подогрев", "Зона реакции", "Продукты, 25 мм")
COLORS = ("#0072b2", "#d55e00", "#009e73")


def save(fig, path):
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


def profiles(run, output, phi):
    folder = case_directory(run, phi, "main")
    data = np.load(folder / "profiles.npz")
    meta = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    det = data["c_det"][:, data["radical_species_indices"]]
    peak = data["polynomial_scale"]
    zone_left, zone_right = np.array(meta["zone_edges_xi_m"]["0.1"]) * 1000
    decreasing = data["temperature_interval_direction"] < 0
    for key, x, xlabel in (("x", 1000 * data["xi_m"], "ξ, мм"),
                           ("temperature", data["T_K"], "Температура, К")):
        fig, axes = plt.subplots(4, 3, figsize=(13, 10), sharex=True, layout="constrained")
        fig.suptitle(f"φ = {phi:g}  |  Свободно распространяющееся пламя")
        for i, radical in enumerate(RADICALS):
            plots = (
                ((det[:, i], "Детальное решение"), (data["c_qss"][:, i], "QSS")),
                ((100 * data["error_over_peak"][:, i], "|Δc| / cₘₐₓ"),),
                ((100 * data["epsilon_dir"][:, i], "38 направлений"),
                 (100 * data["epsilon_pair"][:, i], "19 пар")),
                ((100 * data["delta_c"][:, i] / peak[i], "Фактическая"),
                 (100 * data["delta_linear"][:, i] / peak[i], "Линейная")),
            )
            axes[0, i].set_title(radical)
            for j, curves in enumerate(plots):
                ax = axes[j, i]
                for k, (y, label) in enumerate(curves):
                    ax.plot(x, y, "-" if k == 0 else "--", color=COLORS[k], lw=1.35, label=label)
                    if key == "temperature":
                        # Draw the cooling intervals separately in their spatial order.
                        indices = np.flatnonzero(decreasing)
                        segments = np.column_stack((indices, indices + 1))
                        if len(segments):
                            ax.plot(x[segments].T, y[segments].T, ls=":", lw=1.6, color=COLORS[k])
                ax.grid(alpha=0.25)
                if key == "x":
                    ax.axvspan(zone_left, zone_right, color="#dddce5", alpha=0.45, zorder=-1)
                    ax.set_xscale("symlog", linthresh=1)
                if j == 0:
                    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
                if j == 3:
                    ax.axhline(0, color="0.5", lw=0.6)
            axes[-1, i].set_xlabel(xlabel)
        for ax, label in zip(axes[:, 0], ("c, кмоль/м³", "|Δc| / cₘₐₓ, %", "ε, %",
                                         "Δc / cₘₐₓ, %")):
            ax.set_ylabel(label)
            ax.legend(loc="best", fontsize=8)
        save(fig, output / f"phi_{phi:.1f}_{key}.png")


def summaries(run, output):
    with (run / "zones.csv").open(newline="", encoding="utf-8") as file:
        zones = {(float(r["phi"]), r["zone"], r["species"]): r for r in csv.DictReader(file)
                 if float(r["level"]) == 0.1 and r["zone"] in MAIN_ZONES}
    with (run / "maxima.csv").open(newline="", encoding="utf-8") as file:
        maxima = {(float(r["phi"]), r["species"]): r for r in csv.DictReader(file)}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, title, zone in zip(axes, ZONE_NAMES, MAIN_ZONES):
        ax.set_title(title)
        for species, label, color in zip(("O", "OH", "HO2"), RADICALS, COLORS):
            rows = [zones[phi, zone, species] for phi in PHIS]
            values = [100 * float(r["E"]) if r["E_status"] == "ok" else np.nan for r in rows]
            ax.plot(PHIS, values, "o-", label=label, color=color)
        ax.set_xlabel("φ")
        ax.set_xticks(PHIS)
        ax.set_ylabel("E, %")
        ax.grid(alpha=0.3)
    axes[-1].legend()
    save(fig, output / "integral_errors.png")

    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for species, label, color in zip(("O", "OH", "HO2"), RADICALS, COLORS):
        values = [100 * float(maxima[phi, species]["max_error_over_peak"]) for phi in PHIS]
        ax.plot(PHIS, values, "o-", label=label, color=color)
    ax.set(xlabel="φ", ylabel="max |Δc| / max c₍дет₎, %", xticks=PHIS)
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, output / "peak_errors.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    output = args.results / "figures"
    output.mkdir(exist_ok=True)
    for phi in PHIS:
        profiles(args.results, output, phi)
    summaries(args.results, output)


if __name__ == "__main__":
    main()
