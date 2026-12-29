"""Static curvature at fixed M,Q and a repeated solution of coexistence."""

from math import isfinite, sqrt

import numpy as np
from scipy.optimize import brentq

from background.ads import fixed_mass
from background.flat import solveBranch
from coexistence.ads import coexistence
from coexistence.flat import equal_area
from critical.ads import tricritical, transmission
from critical.flat import flat_calibration
from interior.ads import interior
from interior.flat import solveInterior
from modes.ads import growth
from modes.flat import RadialPerturbationProblem


def _curvature(boundary, cal, row, step_fraction):
    """Differentiate the source and conjugate using eight sourced backgrounds.

    The two slopes are taken along the static family at fixed mass, charge
    and couplings. At zero source the product of these slopes gives the
    amplitude curvature of the entropy potential. Neither the perturbation
    eigenvalue nor the interior solution enters this differentiation.
    """
    flat = boundary == "flat"
    cr = cal["critical"]
    c = (cal["a2"], cal["a_star"] + row["d"], cal["a6"])
    q = row["Q"] if flat else row["coexistence"]["u"]["Q"]
    kappa = cal["hierarchy"]["kappa"] if flat else 3 * cal["A"] / cal["hierarchy"]["Tc"]

    def source_and_conjugate(e):
        if flat:
            bg = solveBranch(e, q, c, True)
            return bg["source"], bg["Pi"]
        bg = fixed_mass(e, q, c, cr["Mc"], cr["h"], 5e-14, 2e-8,
                        reference=(cr["h"], cr["Qc"]))
        return bg["J"], 3 * bg["response"] / bg["T"]  # L = 1

    e = row["epsilon_u"]
    step = e * step_fraction
    differences = np.array([
        np.subtract(source_and_conjugate(e + i * step), source_and_conjugate(e - i * step))
        for i in range(1, 5)
    ])
    # Eighth-order centered first derivative on both columns.
    weights = np.array([4 / 5, -1 / 5, 4 / 105, -1 / 280])
    source_slope, conjugate_slope = weights @ differences / step
    K = float(source_slope * conjugate_slope / kappa)
    if not (isfinite(K) and K < 0 and conjugate_slope > 0):
        raise ArithmeticError(f"Invalid intermediate curvature at {boundary} {c}")
    return dict(d=row["d"], step_fraction=step_fraction, K=K,
                rate_ratio=row["Omega"] / (-cal["D"] * K),
                curvature_ratio=K / (-4 * cal["v"] * e**4))


def _repeat_flat(a2, a6, d):
    """Retune the static hierarchy and reselect the flat saddle at fixed d."""
    cal = flat_calibration(a2, a6, refine_hierarchy=True)
    c = (a2, cal["a_star"] + d, a6)
    eq = equal_area(cal, d, useRefinedTolerances=False)
    q, et = eq["area_root_charge"], eq["psi_H"]
    e = brentq(lambda x: solveBranch(x, q, c, False)["source"],
               .35 * et, .8 * et, xtol=2e-11, rtol=2e-10)
    u = solveBranch(e, q, c, False)
    problem = RadialPerturbationProblem(e, u["QH"], c, False)
    mode = problem.growthMode(outerFactor=48., relativeTolerance=4e-11, matchingRadius=1.5)
    beta = solveInterior(u, c, False)["beta"]
    return cal["C"], q, e, mode["omega_M"], beta


def _repeat_ads(a2, a6, d):
    """Repeat AdS onset, source fits, mode transmission and the two integrations."""
    cr = tricritical(mu=a2, a6=a6, h=.3, span=.04, tol=2e-13, offset=2e-7)
    C = transmission(cr, tol=2e-13, offset=2e-7)["C_predicted"]
    u = coexistence(cr, d, tol=2e-13, offset=2e-7)["u"]
    mode = growth(u, tol=1e-12, match_factor=1.7)
    if mode["stable"]:
        raise ArithmeticError("No AdS growing mode after reselecting the intermediate state")
    beta = interior(u, tol=2e-12, offset=2e-7)["beta"]
    return C, u["Q"], u["e"], mode["Omega"], beta


def review_family(family):
    """Check curvature at two distances and re-solve the closest equilibrium.

    The curvature records give K, Omega/(-D K) and K/(-4 v_* epsilon_u^4)
    at each of two finite-difference steps. The end-to-end check reports
    the alternate values and the signed relative change in p_dyn/p in
    percent. Its charge and amplitude come from new solves at fixed d.
    """
    boundary, cal = family["boundary"], family["calibration"]
    if boundary not in ("flat", "AdS"):
        raise ValueError(f"Unknown boundary condition {boundary}")
    closest = min(family["rows"], key=lambda r: r["d"])
    d = closest["d"]
    points = [r for r in family["rows"] if r["d"] in (.002, d)]
    if len(points) != 2 or d >= .002:
        raise ValueError("Curvature checks require d=0.002 and a closer sample")
    curvature = [_curvature(boundary, cal, row, step) for row in points for step in (.08, .12)]
    repeat = _repeat_flat if boundary == "flat" else _repeat_ads
    C, q, e, rate, beta = repeat(cal["a2"], cal["a6"], d)
    if not all(isfinite(x) and x > 0 for x in (C, q, e, rate, beta)):
        raise ArithmeticError(f"Invalid repeated solution for {boundary} at d={d}")
    ratio = (3 + beta**2) / (3 + sqrt(C / rate))
    baseline = closest["p_dynamic"] / closest["p"]
    end_to_end = dict(d=d, C=C, Q=q, epsilon_u=e, Omega=rate, beta=beta,
                      p_ratio=ratio, change_percent=100 * (ratio / baseline - 1))
    return dict(curvature=curvature, end_to_end=end_to_end)
