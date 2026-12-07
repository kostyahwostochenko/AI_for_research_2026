"""Detailed reference on the same refined mesh used in the tail comparison."""

import numpy as np
import cantera as ct
from reference import inlet, OUT, MECH, PHIS
from directional_model import RESULTS as D

for phi in PHIS:
    z = np.load(OUT / f"full_{phi}.npz")
    x = z["x"]
    fine = np.sort(np.r_[x, (x[1:] + x[:-1]) / 2])
    nodes = np.concatenate(
        [
            np.linspace(l, r, max(1, int(np.ceil((r - l) / 0.00025))), endpoint=False)
            for l, r in zip(fine[:-1], fine[1:])
        ]
        + [fine[-1:]]
    )
    g = ct.Solution(MECH)
    inlet(g, phi)
    f = ct.FreeFlame(g, grid=nodes)
    f.set_initial_guess()
    for k, v in [("T", z["T"]), ("velocity", z["u"]), *zip(z["names"], z["Y"])]:
        f.flame.set_profile(str(k), x / x[-1], v)
    f.set_max_grid_points(f.flame, 5000)
    f.solve(loglevel=0, refine_grid=False)
    np.savez_compressed(
        D / f"tail250_full_{phi}.npz",
        x=f.grid,
        T=f.T,
        Y=f.Y,
        names=g.species_names,
        heat=f.heat_release_rate,
        u=f.velocity,
    )
    print(phi, f.velocity[0], f.T[-1])
