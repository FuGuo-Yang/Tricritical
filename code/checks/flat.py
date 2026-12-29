"""Flat-space branch stability and numerical sensitivities for Table S5.

Pass the current calculation's in-memory family to check_family. The
coexistence point is held fixed while the numerical settings are varied.
All relative changes and the propagated sensitivity are given in percent.
"""

from math import exp, isfinite, sqrt

from scipy.optimize import brentq

from background.flat import solveBranch, solveExterior
from coexistence.flat import solveZeroSource
from coexistence.flat_response import centerDeriv
from critical.flat_hierarchy import solveExteriorJets
from interior.flat import solveInterior
from modes.flat import RadialPerturbationProblem


def _couplings(cal, row):
    return (cal["a2"], cal["a_star"] + row["d"], cal["a6"])


def check_nodes(cal, row):
    """Count zeros of the regular zero-rate Jacobi field on RN, u and eq.

    Each branch has the same ADM mass, electric charge and couplings.
    The horizon-unit charge Q/r_H is evaluated separately on every branch.
    """
    c = _couplings(cal, row)
    rn = solveBranch(0.0, row["Q"], c)
    eq = row.get("equal_state")
    if eq is None:
        eq = solveZeroSource(row["epsilon_eq"], c, True)
    branches = {
        "RN": (0.0, rn["QH"]),
        "u": (row["epsilon_u"], row["exterior"]["QH"]),
        "eq": (row["epsilon_eq"], eq["QH"]),
    }
    counts, radii, sources = {}, {}, {}
    for name, (epsilon, qh) in branches.items():
        problem = RadialPerturbationProblem(epsilon, qh, c, True)
        radii[name] = problem.jacobiNodes
        counts[name] = len(radii[name])
        sources[name] = problem.jacobiBoundaryValue
    expected = {"RN": 0, "u": 1, "eq": 0}
    if counts != expected:
        raise RuntimeError(f"Unexpected Jacobi node counts at {c}, d={row['d']}: {counts}")
    # Differentiating the scalar source at fixed horizon radius and charge
    # requires keeping Q/r_H constant instead of repeating the fixed-M solve.
    epsilon, qh = branches["u"]

    def boundary_source(e):
        return e * solveExterior(e, qh, c, 5e-14, 2e-8)[1]

    step = min(2e-4, epsilon / 4)
    derivative = centerDeriv(boundary_source, epsilon, step)
    return dict(d=row["d"], counts=counts, radii_over_rH=radii, jacobi_sources=sources,
                source_step=step, source_derivative=derivative,
                source_abs_diff=abs(derivative - sources["u"]))


def _refined_calibration(cal):
    # Recompute the tricritical coupling before evaluating v_* at the new setting.
    qh = cal["critical"]["QH"]
    base, _ = solveExteriorJets(qh, cal["a2"], 0.0, useRefinedTolerances=True)
    refined, _ = solveExteriorJets(qh, cal["a2"], base["a4_star"], cal["a6"], True)
    sigma = refined["p0"]
    D = sigma / (cal["r_c"] * (1 + sigma**2))
    return dict(a_star=base["a4_star"], v=refined["v_horizon"], D=D,
                C=4 * D * refined["v_horizon"] / cal["b"]**4)


def _rate(problem, seed, outer, match):
    # The original solution only centers the bracket. Both shooting solutions
    # are integrated again, including at the endpoints of the bracket.
    if len(problem.jacobiNodes) != 1:
        raise RuntimeError("Expected one Jacobi node on the intermediate branch")
    factor = problem.massHorizon * exp(problem.boundaryLogRedshift)
    center = seed / factor

    def mismatch(rate):
        return problem.modeMismatch(rate, outer, 4e-11, matchingRadius=match)

    root = brentq(mismatch, 0.98 * center, 1.02 * center,
                  xtol=min(2e-13, center * 1e-6), rtol=2e-10)
    return root * factor


def sensitivity(cal, row):
    """Recompute C, Omega and beta at changed settings for one flat solution.

    For each quantity take the largest absolute relative change. Propagate
    them through p_dyn/p = (3 + beta**2)/(3 + sqrt(C/Omega)) to first
    order, adding absolute contributions. This measures numerical response
    to the chosen tests at fixed background parameters.
    """
    refined = _refined_calibration(cal)
    c = _couplings(cal, row)
    args = (row["epsilon_u"], row["exterior"]["QH"], c)
    baseline = RadialPerturbationProblem(*args, True)
    changed = RadialPerturbationProblem(*args, False)
    omega, beta = row["Omega"], row["beta"]
    rates = {
        "outer_48": _rate(baseline, omega, 48, 1.7),
        "match_1.3": _rate(baseline, omega, 32, 1.3),
        "match_1.5": _rate(baseline, omega, 32, 1.5),
        "tolerance_and_offset": _rate(changed, omega, 32, 1.7),
    }
    alternate = solveInterior(row["exterior"], c, False)
    if not all(isfinite(v) and v > 0 for v in
               (*rates.values(), alternate["beta"], omega, beta, refined["C"], cal["C"])):
        raise RuntimeError("Invalid flat sensitivity calculation")
    delta_c = 100 * abs(refined["C"] / cal["C"] - 1)
    delta_omega = 100 * max(abs(rate / omega - 1) for rate in rates.values())
    delta_beta = 100 * max(abs(alternate["beta"] / beta - 1),
                           row["interior"]["tail_drift"], alternate["tail_drift"])
    s = sqrt(cal["C"] / omega)
    combined = (0.5 * s / (3 + s) * (delta_c + delta_omega)
                + 2 * beta**2 / (3 + beta**2) * delta_beta)
    return dict(d=row["d"], C_percent=delta_c, Omega_percent=delta_omega,
                beta_percent=delta_beta, combined_percent=combined,
                calibration_refined=refined, Omega_variants=rates,
                beta_alternate=alternate["beta"],
                beta_endpoint_drift=max(row["interior"]["tail_drift"],
                                        alternate["tail_drift"]))


def check_family(family):
    """Check all flat node counts and run Table S5 tests at the nearest sample."""
    if family["boundary"] != "flat":
        raise ValueError("A flat family is required")
    cal, rows = family["calibration"], family["rows"]
    nodes = [check_nodes(cal, row) for row in rows]
    tests = sensitivity(cal, min(rows, key=lambda row: row["d"]))
    return dict(boundary="flat", a2=cal["a2"], a6=cal["a6"],
                nodes=nodes, sensitivity=tests)
