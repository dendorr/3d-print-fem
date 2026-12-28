"""Fatigue life from r = load / static failure load per voxel: Basquin with Goodman mean correction."""

import numpy as np

# r_ar = A (2N)^b. Estimate for printed PETG carried over from the original engine
# (compared there with J. Compos. Sci. 2021, 5(3), 76: S-N at R = 0.4, 5 Hz).
BASQUIN_A, BASQUIN_B = 1.0, -0.11


def _life(r_a, r_m, A, b):
    """Goodman r_ar = r_a / (1 - r_m) (tensile mean only), then Basquin."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r_ar = np.where(r_m > 0, r_a / np.maximum(1 - r_m, 1e-9), r_a)
        N = 0.5 * (np.maximum(r_ar, 1e-12) / A) ** (1.0 / b)
    return np.where(r_m >= 1, 0.0, N)


def cycles(r_max, R, A, b, r_opp=None, reversing=None):
    """Load cycles to failure; r_max is r at the peak load F.

    R >= 0: cycle between R*F and F.
    R < 0 (load reverses): r_opp = r at the opposite peak |R|*F, solved with the load reversed.
      Where the stress inverts (`reversing`): one cycle between +r_max and -r_opp. Where it does not
      (e.g. prying: tension both ways): two cycles 0 -> r_max and 0 -> r_opp per load cycle, damage summed.
    Without r_opp the solution is taken as linear and symmetric (r_opp = |R| r_max, inverting).
    """
    r_max = np.asarray(r_max, float)
    if R >= 0:
        return _life(r_max * (1 - R) / 2, r_max * (1 + R) / 2, A, b)
    r_opp = abs(R) * r_max if r_opp is None else np.asarray(r_opp, float)
    rev = np.ones(len(r_max), bool) if reversing is None else reversing
    hi, lo = np.maximum(r_max, r_opp), np.minimum(r_max, r_opp)
    inverted = _life((r_max + r_opp) / 2, (hi - lo) / 2, A, b)
    with np.errstate(divide="ignore", over="ignore"):
        damage = (1.0 / np.maximum(_life(r_max / 2, r_max / 2, A, b), 1e-300)
                  + 1.0 / np.maximum(_life(r_opp / 2, r_opp / 2, A, b), 1e-300))
        pulsating = 1.0 / damage
    return np.where(rev, inverted, pulsating)


def allowable_scale(N_target, R, A, b, r_max, r_opp=None, reversing=None):
    """Factor k on the load such that the shortest life over all voxels is N_target."""
    if len(r_max) == 0 or (np.max(r_max) <= 0 and (r_opp is None or np.max(r_opp) <= 0)):
        return np.inf

    def shortest(k):
        return float(np.min(cycles(k * r_max, R, A, b, None if r_opp is None else k * r_opp, reversing)))

    lo, hi = 1e-4, 1e4
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        if shortest(mid) >= N_target:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1.0001:
            break
    return lo


def allowable_ratio(N, R, A, b):
    """r_max giving N cycles: inverse of `cycles` for R >= 0 or linear reversal."""
    r_ar = A * (2 * N) ** b
    return r_ar / ((1 - R) / 2 + r_ar * (1 + R) / 2)
