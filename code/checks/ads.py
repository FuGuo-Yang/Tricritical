"""AdS refits, fixed-background refinements and independent hierarchy checks."""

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
    result = dict(boundary="AdS", a2=a2, a6=a6, sensitivity=sensitivity,
                  hierarchy_check=comparison)
    if (a2, a6) == (1., 0.):
        spectral = []
        for sample in family["rows"]:
            if sample["d"] not in (.005, .002, .0002):
                continue
            for degree in (50, 60, 70, 80, 90):
                check = collocation_rate(sample["coexistence"]["u"], degree)
                delta = 100 * (check / sample["Omega"] - 1)
                if check <= 0 or abs(delta) > .1:
                    raise ArithmeticError("AdS shooting and collocation disagree")
                spectral.append(dict(d=sample["d"], degree=degree, Omega=check,
                                     shooting=sample["Omega"], difference_percent=delta))
        result["collocation"] = spectral
    return result


def collocation_rate(u, degree):
    """Recompute the small, real AdS growth eigenvalue by Chebyshev collocation.

    In the compact coordinate z=r_H/r, write the master field as
    exp(Omega*r_star) F(z), impose F(0)=0, and include the regular horizon
    equation at z=1. The resulting matrix pencil is linear in Omega. Its
    coefficients use the same static exterior as shooting, but neither
    matching radii nor shooting eigenvalues enter this calculation.
    """
    from math import exp
    from scipy.linalg import eigvals
    from modes.ads import background, radial_potential

    e, h, q, c = u["e"], u["h"], u["Q"], u["c"]
    b = bg.exterior(e, h, q, c, u["tol"], u["offset"], True)
    z = .5 * (1 - np.cos(np.pi * np.arange(degree + 1) / degree))
    weight = (-1.)**np.arange(degree + 1)
    weight[[0, -1]] *= .5
    diff = z[:, None] - z[None, :]
    np.fill_diagonal(diff, 1.)
    D = (weight[None, :] / weight[:, None]) / diff
    D -= np.diag(D.sum(axis=1))
    D2 = D @ D
    L = np.zeros_like(D)
    for i, t in enumerate(z[1:], 1):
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
    values = eigvals(L[1:, 1:], 2*h*D[1:, 1:])
    real = values.real[np.isfinite(values) & (np.abs(values.imag) < 1e-10)]
    if not real.size:
        raise ArithmeticError("Missing real AdS collocation eigenvalue")
    return float(real[np.argmin(abs(real))] * exp(b["chi_inf"]))
