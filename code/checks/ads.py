"""AdS source fits, numerical sensitivities, Jacobi nodes and spectral checks."""

from math import isclose, sqrt

import numpy as np
from scipy.optimize import brentq

from background import ads as bg
from critical import ads as calibration
from critical.ads_hierarchy import evaluate
from interior.ads import interior
from modes.ads import growth


def _refit(cr, degree, span):
    """Retune the zero of the fitted cubic coefficient for one fit window."""
    cache = {}

    def fit(a4):
        if a4 not in cache:
            data = calibration.coefficients(cr, a4, cr["a6"], span, 5e-14, 2e-8)
            x = (np.array(data["eps"]) / span) ** 2
            poly = np.polynomial.polynomial.polyfit(x, data["j"], degree)
            cache[a4] = (poly[1] / span**2, poly[2] / span**4)
        return cache[a4]

    root = brentq(lambda a: fit(a)[0], cr["a_star"] - 1e-4,
                  cr["a_star"] + 1e-4, xtol=2e-10)
    g, v = fit(root)
    return dict(degree=degree, span=span, a_star=root, g_residual=g, v=v)


def check_family(family):
    """Check one fresh AdS family containing its closest point at d=0.0002.

    Hold the saddle's horizon amplitude, radius, charge and couplings fixed
    when changing the background, perturbation and interior integration
    parameters. Refit C independently, with the same critical RN zero mode.
    All reported percentage sensitivities use the baseline as denominator.
    """
    cal = family["calibration"]
    cr, a2, a6 = cal["critical"], cal["a2"], cal["a6"]
    row = min(family["rows"], key=lambda r: r["d"])
    if family["boundary"] != "AdS" or not isclose(row["d"], .0002):
        raise ValueError("AdS refinement requires the d=0.0002 saddle")
    u = row["coexistence"]["u"]
    C, rate, beta = cal["C"], row["Omega"], row["beta"]
    hierarchy = cal["hierarchy"]
    refined = evaluate(a2, .3, tol=5e-14, offset=2e-8)
    key = {0.: "v_a6_0", .5: "v_a6_0p5"}[a6]
    comparison = dict(
        a_star_ode=hierarchy["a_star"], a_star_fit=cal["a_star"],
        v_ode=hierarchy[key], v_fit=cal["v"],
        a_star_abs=abs(hierarchy["a_star"] - cal["a_star"]),
        v_relative=abs(hierarchy[key] / cal["v"] - 1),
        v_refinement_relative=abs(refined[key] / hierarchy[key] - 1),
    )
    if comparison["a_star_abs"] > 1e-8 or comparison["v_relative"] > 1e-5:
        raise ArithmeticError("AdS source fit disagrees with the zero-mode hierarchy")

    fits = []
    for degree in (3, 4, 5):
        for span in (.03, .04, .05):
            refit = _refit(cr, degree, span)
            refit["C"] = 4 * cal["D"] * refit["v"] / cal["b"]**4
            fits.append(refit)
    changes_C = [abs(f["C"] / C - 1) for f in fits]
    # Check the propagation to the inner RN horizon separately from the fits.
    tr = calibration.transmission(cr, tol=2e-13, offset=2e-7)
    changes_C.append(abs(tr["C_predicted"] / C - 1))

    modes = []
    for bg_tol, offset, mode_tol in ((5e-14, 2e-8, 3e-13),
                                      (2e-13, 2e-7, 1e-12)):
        for match in (1.3, 1.5, 1.7):
            shifted = dict(u, tol=bg_tol, offset=offset)
            mode = growth(shifted, tol=mode_tol, match_factor=match)
            if mode["stable"] or mode["Omega"] <= 0:
                raise ArithmeticError("No growing mode in the AdS refinement")
            modes.append(dict(background_tol=bg_tol, offset=offset,
                              shooting_tol=mode_tol, match=match,
                              Omega=mode["Omega"], residual=mode["residual"]))
    changes_rate = [abs(m["Omega"] / rate - 1) for m in modes]
    extra = interior(u, tol=2e-12, offset=2e-7)
    changes_beta = [abs(v / beta - 1) for result in (row["interior"], extra)
                    for v in result["beta_samples"]]
    dC, dOmega, dbeta = (100 * max(x) for x in (changes_C, changes_rate, changes_beta))
    s = sqrt(C / rate)
    combined = .5 * s / (3 + s) * (dC + dOmega) + 2 * beta**2 / (3 + beta**2) * dbeta
    sensitivity = dict(d=row["d"], C=C, Omega=rate, beta=beta, C_percent=dC,
                       Omega_percent=dOmega, beta_percent=dbeta,
                       combined_percent=combined, source_refits=fits,
                       C_alternate_transmission=tr["C_predicted"],
                       mode_variants=modes, beta_samples=row["interior"]["beta_samples"],
                       beta_samples_alternate=extra["beta_samples"])
    nodes = [check_nodes(row) for row in family["rows"]]
    spectral = []
    for sample in family["rows"]:
        if sample["d"] not in (.005, .002, .0002):
            continue
        for degree in (50, 60, 70, 80, 90):
            check, residual = collocation_rate(sample["coexistence"]["u"], degree,
                                               return_residual=True)
            delta = 100 * (check / sample["Omega"] - 1)
            if not (check > 0 and abs(delta) <= .1):
                raise ArithmeticError("AdS shooting and collocation disagree")
            spectral.append(dict(d=sample["d"], degree=degree, Omega=check,
                                 shooting=sample["Omega"], difference_percent=delta,
                                 residual=residual))
    return dict(boundary="AdS", a2=a2, a6=a6, sensitivity=sensitivity,
                hierarchy_check=comparison, nodes=nodes, collocation=spectral)


def check_nodes(row):
    """Count exterior zeros of the static Jacobi field on RN, u and eq.

    Differentiate the scalar profile at fixed r_H and Q with two fourth-order
    centered stencils. The increasing z=r_H/r grid includes the AdS boundary
    and the horizon. The horizon value is exactly one by normalization.
    """
    co = row["coexistence"]
    u, eq = co["u"], co["t"]
    branches = {"RN": (0., co["rn_h"]), "u": (u["e"], u["h"]),
                "eq": (eq["e"], eq["h"])}
    grid = .5 * (1 - np.cos(np.linspace(0., np.pi, 2049)))
    # Extend to the horizon by the known Jacobi value, never by extrapolation.
    grid[:-1] *= 1 / (1 + u["offset"])
    steps = [1.5e-4, 7.5e-5]
    result = dict(d=row["d"], steps=steps)
    for step, suffix in zip(steps, ("", "_refined")):
        counts, sources, radii = {}, {}, {}
        for label, (e, h) in branches.items():
            def profile(eps):
                b = bg.exterior(eps, h, u["Q"], u["c"], u["tol"], u["offset"], True)
                return eps * b["sol"].sol(grid[:-1])[1]

            w = np.empty_like(grid)
            w[:-1] = ((profile(e-2*step) - profile(e+2*step))
                      + 8 * (profile(e+step) - profile(e-step))) / (12*step)
            w[-1] = 1.
            if not np.all(np.isfinite(w)) or w[0] == 0:
                raise ArithmeticError("Degenerate AdS Jacobi field")
            nz = np.flatnonzero(w)
            cross = np.flatnonzero(w[nz[:-1]] * w[nz[1:]] < 0)
            i, j = nz[cross], nz[cross+1]
            z = grid[i] - w[i] * (grid[j]-grid[i]) / (w[j]-w[i])
            counts[label] = len(z)
            radii[label] = (1 / z).tolist()
            sources[label] = float(w[0])
        if counts != {"RN": 0, "u": 1, "eq": 0}:
            raise ArithmeticError(f"Unexpected AdS nodes at {u['c']}, step={step}: {counts}")
        result["counts" + suffix] = counts
        result["radii_over_rH" + suffix] = radii
        result["jacobi_sources" + suffix] = sources
    return result


def collocation_rate(u, degree, *, return_residual=False):
    """Compute the small positive AdS growth rate by Chebyshev collocation.

    In z=r_H/r, set Psi=exp(Omega*r_star) F(z), F(0)=0 and F(1)=1.
    Eliminate the interior nodes at each trial rate and solve the regular
    horizon equation. The static background is shared with shooting. No
    shooting result or matching radius enters the collocation problem.
    Return the rate in boundary time and optionally the largest rowwise
    relative residual of the full collocation equations.
    """
    from math import exp
    from scipy.linalg import lu_factor, lu_solve
    from modes.ads import background, radial_potential

    e, h, q, c = u["e"], u["h"], u["Q"], u["c"]
    b = bg.exterior(e, h, q, c, u["tol"], u["offset"], True)
    # Accumulate differentiation matrices and residuals in extended precision
    # where available. The linear solves use double precision throughout.
    pi = np.arccos(np.longdouble(-1))
    z = .5 * (1 - np.cos(pi * np.arange(degree + 1) / degree))
    weight = (-1.)**np.arange(degree + 1)
    weight[[0, -1]] *= .5
    diff = z[:, None] - z[None, :]
    np.fill_diagonal(diff, 1.)
    D = (weight[None, :] / weight[:, None]) / diff
    D -= np.diag(D.sum(axis=1))
    D2 = D @ D
    L = np.zeros_like(D)
    for i, t in enumerate(z[1:].astype(float), 1):
        r = h / t
        if i < degree:
            m, v, f, chi = background(b, t)
            N, _, _, U = radial_potential(b, r)
            K = N * t**2
            Y = bg.coupling(e * v, *c)[0]
            # The logarithmic redshift derivative cancels the kinetic
            # contribution to d(K exp(-chi))/dz.
            Kz = 2*t - 6*m*t*t/h + q*q*Y*t**3/h**2
        else:
            N, chi, K = 0., 0., 0.
            Y, Yp, Ypp = bg.coupling(e, *c)
            gap = h*b["D"]
            Kz = -gap
            pr = q*q*Yp/(2*h**3*gap)
            U = -2*gap*pr**2 + 2*q*q*Yp*pr/h**3 + q*q*Ypp/(2*h**4)
        L[i] = exp(-chi) * (K * D2[i] + Kz * D[i])
        L[i, i] -= exp(-chi) * (1-N+3*r*r-q*q*Y/r**2+r*r*U)
    # The near-zero mode makes a full generalized eigenvalue solve sensitive
    # to roundoff. A fixed horizon amplitude removes this near-null direction.
    A, B = L[1:, 1:], 2*h*D[1:, 1:]
    scale = np.max(abs(A), axis=1, keepdims=True)
    A, B = A / scale, B / scale

    def profile(rate):
        matrix = A - rate*B
        f = np.ones(degree, dtype=np.longdouble)
        lu = lu_factor(matrix[:-1, :-1].astype(float))
        f[:-1] = lu_solve(lu, -matrix[:-1, -1].astype(float))
        # A residual correction also reduces sensitivity to collocation order.
        f[:-1] -= lu_solve(lu, (matrix[:-1] @ f).astype(float))
        return f

    def horizon_residual(rate):
        return float((A[-1] - rate*B[-1]) @ profile(rate))

    # Bracket the soft mode from zero in horizon time, independently of shooting.
    left, right = horizon_residual(0.), 1e-6
    while left * horizon_residual(right) > 0:
        right *= 4
        if right > 1.:
            raise ArithmeticError("No positive AdS collocation root found")
    rate = brentq(horizon_residual, 0., right, xtol=1e-19, rtol=1e-13)
    f = profile(rate)
    residual = float(np.max(abs((A - rate*B) @ f) / ((abs(A) + rate*abs(B)) @ abs(f))))
    if not (rate > 0 and residual < 1e-10):
        raise ArithmeticError("AdS collocation residual too large or nonpositive rate")
    omega = float(rate * exp(b["chi_inf"]))
    return (omega, residual) if return_residual else omega
