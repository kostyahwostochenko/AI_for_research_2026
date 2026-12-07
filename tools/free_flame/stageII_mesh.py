"""Paired mesh check for the reverse and forward-only second stages."""

import json
import numpy as np
import cantera as ct
from reference import PHIS, inlet, table
from directional_model import RESULTS as D, DirectionalChemistry
from reduced import carrier, BULK


def refined(tag, phi, tail_step=None):
    z = np.load(D / f"{tag}_{phi}.npz")
    chem = DirectionalChemistry(json.loads(str(z["directional_config"])))
    g = carrier(chem)
    inlet(g, phi)
    x = z["x"]
    nodes = np.sort(np.r_[x, (x[1:] + x[:-1]) / 2])
    if tail_step:
        nodes = np.concatenate(
            [
                np.linspace(
                    left,
                    right,
                    max(1, int(np.ceil((right - left) / tail_step))),
                    endpoint=False,
                )
                for left, right in zip(nodes[:-1], nodes[1:])
            ]
            + [nodes[-1:]]
        )
    f = ct.FreeFlame(g, grid=nodes)
    f.set_initial_guess()
    for k, v in [("T", z["T"]), ("velocity", z["u"]), *zip(BULK, z["Y"])]:
        f.flame.set_profile(k, x / x[-1], v)
    f.flame.set_steady_tolerances(H=(1e-7, 1e-24))
    f.flame.set_transient_tolerances(H=(1e-6, 1e-24))
    f.set_max_grid_points(f.flame, 5000)
    f.solve(loglevel=0, refine_grid=False)
    if tail_step:
        rad = []
        stages = []
        for i in range(len(nodes)):
            g.TPY = f.T[i], ct.one_atm, f.Y[:, i]
            a, b, v = chem.evaluate(g.T, g.concentrations)
            rad.append(v)
            stages.append([a, b])
        np.savez_compressed(
            D / f"tail{int(round(tail_step*1e6))}_{tag}_{phi}.npz",
            x=f.grid,
            T=f.T,
            u=f.velocity,
            Y=f.Y,
            names=BULK,
            heat=f.heat_release_rate,
            rho=f.density,
            fast=["O", "OH", "HO2"],
            Cfast=np.array(rad).T,
            stages=np.array(stages).T,
            directional_config=z["directional_config"],
        )
    return dict(
        phi=phi,
        tag=tag,
        Su=f.velocity[0],
        Tout=f.T[-1],
        qmax=max(f.heat_release_rate),
        nodes=len(nodes),
    )


if __name__ == "__main__":
    rows = [refined(tag, phi) for phi in PHIS for tag in ["both23", "forwardII"]]
    table(D / "stageII_refined.csv", rows)
    for step in (0.0005, 0.00025):
        tags = (
            ["both23", "forwardII"]
            if step > 0.0003
            else ["both23", "forwardII", "both23_no10"]
        )
        rows = [refined(tag, phi, step) for phi in PHIS for tag in tags]
        table(D / f"mesh_{int(round(step*1e6))}.csv", rows)
