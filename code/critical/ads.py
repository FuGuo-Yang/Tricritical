"""AdS onset, source calibration and transmission of the critical mode."""

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from background.ads import exterior, fixed_mass, horizon


def onset(mu=1.0, h=1.0, tol=2e-13):
    """Locate the first zero-source RN mode at fixed mu and r_H."""
    ext = math.sqrt(h * h + 3 * h**4)
    prev = None
    for Q in np.r_[
        np.linspace(0.1 * ext, 0.95 * ext, 28),
        np.linspace(0.95 * ext, 0.9999 * ext, 35),
    ]:
        j = exterior(0.0, h, Q, (mu, 0.0, 0.0), tol)["j"]
        if prev is not None and j * prev[1] < 0:
            qc = brentq(
                lambda q: exterior(0.0, h, q, (mu, 0.0, 0.0), tol)["j"],
                prev[0],
                Q,
                xtol=8e-15,
            )
            return dict(
                mu=mu, h=h, Qc=qc, Mc=h * (1 + h * h) / 2 + qc * qc / (2 * h)
            )
        prev = (Q, j)
    raise RuntimeError("No fundamental zero mode")


def coefficients(crit, a4, a6=0.0, span=0.055, tol=2e-13, offset=2e-7):
    """Fit psi_0/e in (e/span)^2 through degree four at fixed M,Q.

    All coefficients are free. Rescaling the fit variable improves conditioning.
    The g and v entries are the cubic and quintic source coefficients."""
    eps = np.linspace(0.2, 1.0, 9) * span
    vals = [
        fixed_mass(
            e,
            crit["Qc"],
            (crit["mu"], a4, a6),
            crit["Mc"],
            crit["h"],
            tol,
            offset,
            reference=(crit["h"], crit["Qc"]),
        )["j"]
        for e in eps
    ]
    # Fit in a scaled variable and keep the intercept free as a check on onset.
    fit = np.polynomial.polynomial.polyfit((eps / span) ** 2, vals, 4)
    return dict(
        linear=fit[0],
        g=fit[1] / span**2,
        v=fit[2] / span**4,
        next=fit[3] / span**6,
        eps=eps.tolist(),
        j=vals,
    )


def tricritical(mu=1.0, a6=0.0, tol=2e-13, span=0.055, offset=2e-7, h=1.0):
    """Tune the cubic source coefficient to zero, then compute the quintic one."""
    cr = onset(mu, h=h, tol=tol)
    g0 = coefficients(cr, 0, a6, span, tol, offset)["g"]
    g1 = coefficients(cr, 1, a6, span, tol, offset)["g"]
    ast = brentq(
        lambda a: coefficients(cr, a, a6, span, tol, offset)["g"],
        g0 / (g0 - g1) - 1,
        g0 / (g0 - g1) + 1,
        xtol=2e-10,
    )
    cf = coefficients(cr, ast, a6, span, tol, offset)
    cr.update(a_star=ast, a6=a6, c4=g0 - g1, v=cf["v"], fit=cf)
    # Five-point charge derivative at fixed M.
    dq = 1e-6
    samples = [
        fixed_mass(0, cr["Qc"] + k * dq, (mu, 0, 0), cr["Mc"], cr["h"], tol)["j"]
        for k in (-2, -1, 1, 2)
    ]
    cr["source_Q_slope"] = (samples[0] - 8*samples[1] + 8*samples[2] - samples[3]) / (12*dq)
    return cr


def transmission(cr, tol=2e-13, offset=5e-8):
    """Propagate the critical RN mode to its inner horizon and AdS boundary.

    Return b, A, D=3*A/r_H^2 and C=4*D*v_star/b^4. The inward samples use
    logarithmic distance from the inner horizon. No nonlinear beta enters."""
    h, Q, M, mu = cr["h"], cr["Qc"], cr["Mc"], cr["mu"]
    rn = lambda r: 1 - 2 * M / r + Q * Q / r**2 + r * r
    ri = brentq(rn, h * 0.01, h * (1 - 1e-8), xtol=1e-15)
    a = 1 + h * h + h * ri + ri * ri
    quad = lambda r: r * r + (h + ri) * r + a
    initial, _, _ = horizon(0, h, Q, (mu, 0, 0), -offset)
    r0 = h * (1 - offset)
    x0 = math.log((r0 - ri) / (h - ri))

    def rhs(x, y):
        gap = (h - ri) * math.exp(x)
        r = ri + gap
        return [y[1] / ((r - h) * quad(r)), -mu * Q * Q * y[0] * gap / r**2]

    sol = solve_ivp(
        rhs,
        (x0, -25),
        initial[1:3],
        rtol=tol,
        atol=tol * 0.002,
        method="DOP853",
        dense_output=True,
    )
    samples = [-sol.sol(x)[1] / ((ri - h) * quad(ri)) for x in [-15, -20, -25]]
    ext = exterior(0, h, Q, (mu, 0, 0), tol, offset, True)
    A = -ext["sol"].y[2, -1] / 3
    kd = 3 * A / h**2
    return dict(
        r_inner=ri,
        b=samples[-1],
        b_samples=samples,
        A_boundary=A,
        dynamical_coefficient=kd,
        C_predicted=4 * kd * cr["v"] / samples[-1] ** 4,
    )
