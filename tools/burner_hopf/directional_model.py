import numpy as np
from numba import njit
from reduced import Chemistry, FAST, BULK, POWERS, polynomial_root
from settings import MECH

BRANCH = {1: 1, 2: -1, 13: -1, 14: 1, 17: 1, 18: -1, 21: 1, 22: -1}
RECOMB = {9: 1, 10: -1, 11: 1, 12: -1, 13: 1, 14: -1, 15: 1, 16: -1}


@njit
def scalar_state(poly, z):
    # This branch applies when HO2 is independent of O and the O equation is linear in O.
    loss = -(poly[2, 6] + poly[2, 8] * z)
    b = (poly[2, 0] + z * (poly[2, 2] + z * poly[2, 5])) / loss if loss > 0 else 0.0
    source = (
        poly[0, 0]
        + z * (poly[0, 2] + z * poly[0, 5])
        + b * (poly[0, 6] + z * poly[0, 8])
    )
    decay = -(poly[0, 1] + z * poly[0, 4] + b * poly[0, 7])
    if decay <= 0 and source > 0:
        return np.inf, 0.0, b
    o = source / decay if decay > 0 else 0.0
    v = np.array([1.0, o, z, o * o, o * z, z * z, b, o * b, z * b])
    return poly[1] @ v, o, b


@njit
def scalar_root(nu, coeff):
    poly = nu @ coeff
    lo = 0.0
    hi = 1.0
    residual, o, b = scalar_state(poly, hi)
    for _ in range(150):
        if residual <= 0:
            break
        hi *= 2.0
        residual, o, b = scalar_state(poly, hi)
    if residual > 0:
        raise ValueError("No bracket for positive OH")
    for _ in range(230):
        z = 0.5 * (lo + hi)
        residual, o, b = scalar_state(poly, z)
        if residual > 0:
            lo = z
        else:
            hi = z
        if hi - lo <= 5e-13 * hi:
            break
    return o, z, b


@njit
def masked_kernel(k, c, cols, bp, eff, nu, scales, factored):
    coeff = np.zeros((len(k), 9))
    physical = np.empty(len(k))
    h = c[1]
    for j in range(len(k)):
        value = k[j] * (np.dot(eff[j], c) if eff[j, 0] >= 0 else 1.0)
        for i in range(len(c)):
            if i != 1:
                value *= c[i] ** bp[j, i]
        physical[j] = value * h ** bp[j, 1]
        if not factored:
            coeff[j, cols[j]] = physical[j]
        elif scales[j] >= 0:
            coeff[j, cols[j]] = value * h ** scales[j]
    scalar = not np.any(
        nu[2] * ((cols == 1) | (cols == 3) | (cols == 4) | (cols == 7))
    ) and not np.any(nu[0] * (cols == 3))
    if scalar:
        o, oh, b = scalar_root(nu, coeff)
    else:
        _, o, oh, b = polynomial_root(nu, coeff)
    scaled = np.array([1.0, o, oh, o * o, o * oh, oh * oh, b, o * b, oh * b])
    if min(o, oh, b) < 0 or not np.all(np.isfinite(scaled)):
        raise ValueError("Nonphysical QSS root for selected directions")
    if scalar:
        values = coeff @ scaled
        if np.max(np.abs(nu @ values) / (np.abs(nu) @ values + 1e-28)) > 1e-7:
            raise ValueError("Unresolved QSS balance for selected directions")
    if factored:
        o *= h
        oh *= h
    v = np.array([1.0, o, oh, o * o, o * oh, oh * oh, b, o * b, oh * b])
    return physical * v[cols], np.array([o, oh, b])


class DirectionalChemistry(Chemistry):
    def __init__(self, config, mechanism=MECH):
        super().__init__([], mechanism)
        self.config = config
        self.cols = self.fc.T.flatten()
        self.bpow = np.ascontiguousarray(
            self.bp.transpose(1, 0, 2).reshape(-1, len(BULK))
        )
        self.collider = np.repeat(self.eff, 2, axis=0)
        self.mask = np.repeat(self.nu, 2, axis=1)
        self.mask[:, 1::2] *= -1
        if set(config) != set(FAST + ["I", "II"]):
            raise ValueError("Expected O, OH, HO2, I, II")
        for row, key in enumerate(FAST):
            allowed = set(np.flatnonzero(self.mask[row]) + 1)
            directions = config[key]
            if (
                not isinstance(directions, list)
                or not directions
                or any(type(i) != int for i in directions)
                or len(set(directions)) != len(directions)
                or not set(directions) <= allowed
            ):
                raise ValueError(f"Invalid {key} directions")
            self.mask[row] *= np.isin(np.arange(1, 27), config[key])
            if self.mask[row].min() >= 0 or self.mask[row].max() <= 0:
                raise ValueError(f"{key} needs both production and consumption")
        self.scales = np.array(
            [
                self.bpow[j, 1] + sum(POWERS[col][:2]) - 1
                for j, col in enumerate(self.cols)
            ]
        )
        self.factored = not np.any((self.scales < 0) & np.any(self.mask != 0, axis=0))
        self.stage = np.zeros((2, 26))
        for row, (key, weights) in enumerate([("I", BRANCH), ("II", RECOMB)]):
            spec = config[key]
            if isinstance(spec, list):
                if any(type(i) != int or i not in weights for i in spec) or len(
                    spec
                ) != len(set(spec)):
                    raise ValueError(f"Invalid {key} direction list")
                terms = {i: weights[i] for i in spec}
            elif isinstance(spec, dict):
                terms = {}
                for label, value in spec.items():
                    i = int(label)
                    if (
                        str(i) != label
                        or not 1 <= i <= 26
                        or type(value) not in (float, int)
                        or not np.isfinite(value)
                    ):
                        raise ValueError(f"Invalid {key} coefficient {label}={value}")
                    terms[i] = value
            else:
                raise ValueError(
                    f"Expected direction list or coefficient map for {key}"
                )
            for i, value in terms.items():
                self.stage[row, i - 1] = value

    def evaluate(self, T, c):
        r, v = masked_kernel(
            self.constants(T).T.flatten(),
            np.maximum(c, 0.0),
            self.cols,
            self.bpow,
            self.collider,
            self.mask,
            self.scales,
            self.factored,
        )
        a, b = self.stage @ r
        return a, b, v
