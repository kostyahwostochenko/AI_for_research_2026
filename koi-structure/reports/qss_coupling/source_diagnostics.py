"""Postprocess G2 reaction-source changes and render summary figures."""
import argparse
import csv
from pathlib import Path
import time

from qss_coupling import (HERE, archive, coverage, csv_rows, inputs, j, np, pair_value, plt,
                          require, series, control, JOINT)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def reaction_diagnostics(repo, deadline):
    previous = j.read_json(JOINT / "audit.json")
    mechanism = repo / "mechanisms/Warnatz.yaml"
    legacy = repo / "tools/qss_diagnostics/qss_manual_fr.py"
    require(all(j.sha(p) == previous["input_sha256"][p.name] for p in (mechanism, legacy)),
            "Input hash differs from G1")
    chemistry = j.Chemistry(mechanism, legacy)
    reaction_map = read_csv(j.SERIES / "results/reaction_map.csv")
    n_reactions = chemistry.gas.n_reactions
    ho2_id = chemistry.ids[2]
    numbering = [2 * i + 1 for i in range(n_reactions)] + [2 * i + 2 for i in range(n_reactions)]
    nu = chemistry.direction_nu[ho2_id]
    indices = sorted(np.flatnonzero(nu), key=numbering.__getitem__)
    labels = [f"R{numbering[k]}" for k in indices]
    equations = {r["direction"]: r["equation"] for r in reaction_map}
    require(all(float(reaction_map[numbering[k] - 1]["HO2"]) == nu[k] for k in indices),
            "Reaction map does not match Cantera")
    samples, summary, graphs = [], [], {}
    for phi in (1.5, 2.0):
        for case in ("main", "wider_extra"):
            profile, meta, joint, _ = inputs(phi, case, chemistry, previous)
            name = f"phi_{phi:.1f}_{case}"
            path = HERE / "pair_profiles" / f"{name}.npz"
            pair_audit = j.read_json(HERE / "audit.json")["cases"][name]
            require(j.sha(path) == pair_audit["pair_sha256"], f"Changed pair archive: {name}")
            pairs = archive(path)
            x = joint["xi_m"]
            lo_by_level = {level: control.boundaries(x, joint["hrr_W_m3"], meta, level)[0][0]
                           for level in control.ZONE_LEVELS}
            preheat = np.arange(len(x)) <= np.searchsorted(x, max(lo_by_level.values()))
            c0 = joint["c_ind"][:, 2]
            for col, pair in ((0, "O_HO2"), (1, "OH_HO2")):
                new_c = pair_value(pairs, pair, col)
                valid = preheat & np.isfinite(c0) & np.isfinite(new_c)
                terms = np.full((len(x), len(indices)), np.nan)
                net = np.full(len(x), np.nan)
                change = j.RADICALS[col]
                for i in np.flatnonzero(valid):
                    require(time.time() < deadline, "Deadline reached")
                    base_c = profile["c_det"][i].copy()
                    base_c[ho2_id] = c0[i]
                    trial_c = base_c.copy()
                    trial_c[chemistry.ids[col]] = new_c[i]
                    temperature = profile["T_K"][i]
                    base, qb = chemistry.direct(temperature, base_c)
                    trial, qt = chemistry.direct(temperature, trial_c)
                    db = chemistry.verify_sources(qb, base)[ho2_id]
                    dt = chemistry.verify_sources(qt, trial)[ho2_id]
                    terms[i] = (nu * (qt - qb))[indices]
                    net[i] = trial[ho2_id] - base[ho2_id]
                    j.record(chemistry.checks, "delta_HO2_source", terms[i].sum(), net[i],
                             max(db, dt))
                    for label, term in zip(labels, terms[i]):
                        samples.append(dict(phi=phi, case=case, changed=change, node=i, xi_m=x[i],
                                            T_K=temperature, det_c=base_c[chemistry.ids[col]],
                                            new_c=new_c[i], fixed_HO2=c0[i], direction=label,
                                            equation=equations[label], delta_source=term,
                                            cantera_delta_total=net[i]))
                for level, lo in lo_by_level.items():
                    zone = control.Zone(x, x[0], lo)
                    cov = coverage(zone, joint["c_det"][:, 2], joint["polynomial_scale"][2],
                                   valid, [joint["individual_status"][:, 2], pairs[f"{pair}_status"]])
                    signed = zone.integrate(terms, valid)
                    absolute = series.absolute_integral(zone, terms, valid)
                    net_signed = float(zone.integrate(net, valid))
                    net_abs = float(series.absolute_integral(zone, net, valid))
                    for label, s, a in zip(labels, signed, absolute):
                        summary.append(dict(phi=phi, case=case, changed=change, level=level,
                                            direction=label, equation=equations[label],
                                            signed_integral=s, abs_integral=a,
                                            total_signed_integral=net_signed,
                                            total_abs_integral=net_abs, **cov))
                if case == "main":
                    zone = control.Zone(x, x[0], lo_by_level[.1])
                    absolute = series.absolute_integral(zone, terms, valid)
                    major = np.argsort(absolute)[-4:][::-1]
                    graphs[phi, change] = x, lo_by_level[.1], terms, net, major, labels
    csv_rows(HERE / "ho2_source_terms.csv", samples)
    csv_rows(HERE / "ho2_source_integrals.csv", summary)
    control.write_json(HERE / "source_audit.json", chemistry.checks)
    return graphs


def feedback_diagnostics(repo, deadline):
    """Change only HO2 from its detailed value in the O–OH root state."""
    previous = j.read_json(JOINT / "audit.json")
    chemistry = j.Chemistry(repo / "mechanisms/Warnatz.yaml",
                            repo / "tools/qss_diagnostics/qss_manual_fr.py")
    rows = []
    n = chemistry.gas.n_reactions
    for phi in (1.5, 2.0):
        for case in ("main", "wider_extra"):
            profile, meta, joint, _ = inputs(phi, case, chemistry, previous)
            pairs = archive(HERE / "pair_profiles" / f"phi_{phi:.1f}_{case}.npz")
            x = joint["xi_m"]
            lo_by_level = {level: control.boundaries(x, joint["hrr_W_m3"], meta, level)[0][0]
                           for level in control.ZONE_LEVELS}
            valid = np.isfinite(pairs["O_OH_c"]).all(axis=1) & np.isfinite(joint["c_joint"]).all(axis=1)
            valid[np.searchsorted(x, max(lo_by_level.values())) + 1:] = False
            terms = np.full((len(x), 2, 2 * n), np.nan)
            net = np.full((len(x), 2), np.nan)
            for i in np.flatnonzero(valid):
                require(time.time() < deadline, "Deadline reached")
                base = profile["c_det"][i].copy()
                ids = chemistry.ids[:2]
                base[ids] = pairs["O_OH_c"][i]
                changed = base.copy()
                changed[chemistry.ids[2]] = joint["c_joint"][i, 2]
                w0, q0 = chemistry.direct(profile["T_K"][i], base)
                w1, q1 = chemistry.direct(profile["T_K"][i], changed)
                d0 = chemistry.verify_sources(q0, w0)[ids]
                d1 = chemistry.verify_sources(q1, w1)[ids]
                terms[i] = chemistry.direction_nu[ids] * (q1 - q0)
                net[i] = (w1 - w0)[ids]
                j.record(chemistry.checks, "delta_feedback_source", terms[i].sum(axis=1), net[i],
                         np.maximum(d0, d1))
            for level, lo in lo_by_level.items():
                zone = control.Zone(x, x[0], lo)
                signed = zone.integrate(terms, valid)
                absolute = series.absolute_integral(zone, terms, valid)
                net_signed = zone.integrate(net, valid)
                for col in (0, 1):
                    for k in np.flatnonzero(chemistry.direction_nu[chemistry.ids[col]]):
                        label = f"R{2 * (k % n) + 1 + (k >= n)}"
                        rows.append(dict(phi=phi, case=case, level=level, species=j.RADICALS[col],
                                         direction=label, signed_integral=signed[col, k],
                                         abs_integral=absolute[col, k],
                                         total_signed_integral=net_signed[col]))
    csv_rows(HERE / "feedback_source_integrals.csv", rows)
    checks = j.read_json(HERE / "source_audit.json")
    checks["feedback_sources"] = chemistry.checks
    control.write_json(HERE / "source_audit.json", checks)



def plot_sources(graphs):
    fig, grid = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, ((phi, species), (x, lo, terms, net, major, labels)) in zip(grid.flat, graphs.items()):
        selected = np.isfinite(net) & (x <= lo)
        xx = x[selected]
        signal = abs(net[selected]) + np.sum(abs(terms[selected][:, major]), axis=1)
        significant = xx[signal > 1e-3 * signal.max()]
        left = significant.min() if len(significant) else xx.min()
        ax.plot(1000 * xx, net[selected], color="black", label="Сумма Cantera", lw=1.6)
        for k in major:
            ax.plot(1000 * xx, terms[selected, k], label=labels[k], lw=1)
        ax.axhline(0, color="grey", lw=.6)
        ax.set(title=f"φ = {phi:g} · Изменение {species}",
               xlim=(1000 * (left - .15 * (lo - left)), 1000 * lo),
               xlabel="Относительно пика тепловыделения, мм", ylabel="Δω(HO₂), кмоль/(м³·с)")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        ax.legend(fontsize=8)
        ax.grid(alpha=.22)
    fig.savefig(HERE / "metrics/ho2_source_terms.png", dpi=170)
    plt.close(fig)


def plot_coupling():
    rows = read_csv(HERE / "coupling_zones.csv")
    fig, grid = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for ax, zone, title in zip(grid, series.MAIN_ZONES, ("Подогрев", "Зона реакции", "Продукты, 25 мм")):
        values = {float(r["phi"]): r for r in rows if r["case"] == "main" and float(r["level"]) == .1
                  and r["comparison"] == "symmetric" and r["zone"] == zone and r["status"] == "ok"}
        for field, label in (("A_O_pct", "O"), ("A_OH_pct", "OH"), ("interaction_pct", "Взаимодействие")):
            ax.plot(series.PHIS, [float(values[phi][field]) if phi in values else np.nan
                                  for phi in series.PHIS], ".-", label=label)
        ax.set(title=title, xlabel="φ")
        ax.grid(alpha=.22)
    grid[0].set_ylabel("Доля детального интеграла HO₂, %")
    grid[-1].legend(fontsize=8)
    fig.savefig(HERE / "metrics/ho2_coupling.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    require(time.time() < args.deadline, "Deadline reached")
    (HERE / "metrics").mkdir(exist_ok=True)
    plot_coupling()
    if not args.plots_only:
        plot_sources(reaction_diagnostics(args.repo, args.deadline))
        feedback_diagnostics(args.repo, args.deadline)


if __name__ == "__main__":
    main()


