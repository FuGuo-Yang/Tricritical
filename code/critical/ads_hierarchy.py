"""Independent perturbative zero-mode hierarchy through fifth order in AdS."""

import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import time

def mul(a, b):
    """Multiply two coefficient arrays, retaining orders zero, two and four."""
    return np.convolve(a, b)[:3]


def div(a, b):
    """Divide truncated power series with nonzero b[0], returning three coefficients."""
    c = np.zeros(3)
    for n in range(3):
        c[n] = (a[n] - sum(b[k] * c[n - k] for k in range(1, n + 1))) / b[0]
    return c


def initial_data(mu, h, Q, a4, a6, offset):
    """Horizon Taylor data through O((r-h)^2) and O(epsilon^5)."""
    one = np.array([1.0, 0.0, 0.0])
    s = np.array([0.0, 1.0, 0.0])
    Y = np.array([1.0, -mu, mu * mu / 2 - a4])
    yd = np.array([-mu, mu * mu / 2 - a4, -(mu**3) / 6 + mu * a4 - a6])
    Yn = np.array([-2 * mu, 2 * mu * mu - 4 * a4, -(mu**3) + 6 * mu * a4 - 6 * a6])
    Ypp = np.array(
        [-2 * mu, 6 * mu * mu - 12 * a4, -5 * mu**3 + 30 * mu * a4 - 30 * a6]
    )
    D = ((1 + 3 * h * h) * one - Q * Q * Y / h**2) / h
    pn = Q * Q / (2 * h**4) * div(Yn, D)
    pn2 = mul(pn, pn)
    N2 = (
        -2 * D / h
        + 6 * one
        - Q * Q * mul(s, mul(Yn, pn)) / h**3
        + 2 * Q * Q * Y / h**4
        - h * mul(D, mul(s, pn2))
    )
    p2n = div(
        Q * Q / 2 * (mul(Ypp, pn) / h**4 - 4 * Yn / h**5)
        - mul(2 * D / h + N2 + h * mul(D, mul(s, pn2)), pn),
        2 * D,
    )
    chi1 = -h * mul(s, pn2)
    chi2 = -mul(s, pn2) - 2 * h * mul(s, mul(pn, p2n))
    F1 = Q * Q * Yn / (2 * h * h)
    F2 = Q * Q / 2 * (mul(Ypp, pn) / h**2 - 2 * Yn / h**3 - mul(chi1, Yn) / h**2)
    dr = h * offset
    V = one + pn * dr + 0.5 * p2n * dr * dr
    F = F1 * dr + 0.5 * F2 * dr * dr
    dm = (
        Q * Q * yd / (2 * h * h) * dr
        + 0.25
        * (h * h * mul(D, pn2) + Q * Q * mul(Yn, pn) / h**2 - 2 * Q * Q * yd / h**3)
        * dr
        * dr
    )
    chi = chi1 * dr + 0.5 * chi2 * dr * dr
    return np.r_[V, F, dm[:2], chi[1:]]


def hierarchy(mu, h, Q, a4=0.0, a6=0.0, tol=2e-11, offset=1e-6, dense=False):
    """Integrate ten coupled hierarchy variables at fixed horizon radius and charge.

    Return j,g,v (source coefficients), A (linear response), mass2,mass4 and
    the RHS evaluation count. With dense=True, also return the ODE solution."""
    q2 = Q * Q / (h * h)

    def rhs(u, y):
        v0, v2, v4, f0, f2, f4, m2, m4, c2, c4 = y
        K = (1 - u) * (h * h * (1 + u + u * u) + u * u - q2 * u**3)
        k1 = -2 * m2 * u**3 / (h * K)
        k2 = -2 * m4 * u**3 / (h * K)
        R1 = c2 - k1
        R2 = c4 + 0.5 * c2 * c2 + k1 * k1 - k2 - c2 * k1
        p = -u * u / (h * K)
        t0 = mu * v0
        t2 = mu * v2 + (2 * a4 - mu * mu) * v0**3
        t4 = (
            mu * v4
            + 3 * (2 * a4 - mu * mu) * v0 * v0 * v2
            + (mu**3 / 2 - 3 * mu * a4 + 3 * a6) * v0**5
        )
        dm2 = -(Q * Q * (-mu * v0 * v0) + u * u / K * f0 * f0) / (2 * h)
        dm4 = -(
            Q * Q * (-2 * mu * v0 * v2 + (mu * mu / 2 - a4) * v0**4)
            + u * u / K * (2 * f0 * f2 + f0 * f0 * (2 * c2 - k1))
        ) / (2 * h)
        cfac = u**5 / (h * h * K * K)
        return [
            p * f0,
            p * (f2 + f0 * R1),
            p * (f4 + f2 * R1 + f0 * R2),
            Q * Q / h * t0,
            Q * Q / h * (t2 - t0 * c2),
            Q * Q / h * (t4 - t2 * c2 + t0 * (0.5 * c2 * c2 - c4)),
            dm2,
            dm4,
            cfac * f0 * f0,
            cfac * (2 * f0 * f2 + f0 * f0 * (2 * c2 - 2 * k1)),
        ]

    sol = solve_ivp(
        rhs,
        (1 / (1 + offset), 0.0),
        initial_data(mu, h, Q, a4, a6, offset),
        method="DOP853",
        rtol=tol,
        atol=tol * 0.01,
        dense_output=dense,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    y = sol.y[:, -1]
    out = dict(
        j=y[0], g=y[1], v=y[2], A=-y[3] / 3, mass2=y[6], mass4=y[7], nfev=sol.nfev
    )
    if dense:
        out["sol"] = sol
    return out


def linear_source(mu, h, fraction, tol=2e-11, offset=1e-6):
    """Two-component zero-mode solve using a factored RN metric."""
    Q = h * math.sqrt(1 + 3 * h * h) * fraction
    q2 = (Q / h) ** 2
    D = (1 + 3 * h * h - q2) / h
    pn = -mu * Q * Q / (h**4 * D)
    N2 = -2 * D / h + 6 + 2 * Q * Q / h**4
    p2 = (
        -mu * Q * Q * pn / h**4 + 4 * mu * Q * Q / h**5 - (2 * D / h + N2) * pn
    ) / (2 * D)
    f1 = -mu * Q * Q / h**2
    f2 = -mu * Q * Q * (pn / h**2 - 2 / h**3)
    dr = h * offset
    y0 = [1 + pn * dr + 0.5 * p2 * dr * dr, f1 * dr + 0.5 * f2 * dr * dr]

    def rhs(u, y):
        K = (1 - u) * (h * h * (1 + u + u * u) + u * u - q2 * u**3)
        return [-y[1] * u * u / (h * K), mu * Q * Q / h * y[0]]

    sol = solve_ivp(
        rhs, (1 / (1 + offset), 0.0), y0, method="DOP853", rtol=tol, atol=tol * 0.01
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return float(sol.y[0, -1])


def onset(mu, h, tol, offset):
    """Locate the first nodeless RN zero mode by scanning charge below extremality."""
    previous = None
    fractions = np.r_[np.linspace(0.1, 0.95, 22), np.linspace(0.95, 0.9999, 26)]
    for f in fractions:
        j = linear_source(mu, h, f, tol, offset)
        if previous is not None and j * previous[1] < 0:
            fc = brentq(
                lambda x: linear_source(mu, h, x, tol, offset),
                previous[0],
                f,
                xtol=3e-15,
            )
            return fc * h * math.sqrt(1 + 3 * h * h)
        previous = (f, j)
    raise RuntimeError(
        "No sign change below 0.9999 Qext; this is not a nonexistence proof."
    )


def evaluate(mu, h, tol=2e-11, offset=1e-6):
    """Return an independent AdS critical calibration from first/fifth-order ODEs.

    Includes a_star, quintic coefficients at a6=0 and 0.5, mass cancellations,
    and the independent Green-identity check of the sextic-coupling derivative."""
    started = time.monotonic()
    Q = onset(mu, h, tol, offset)
    a = hierarchy(mu, h, Q, 0.0, 0.0, tol, offset)
    b = hierarchy(mu, h, Q, 1.0, 0.0, tol, offset)
    ast = a["g"] / (a["g"] - b["g"])
    tuned = hierarchy(mu, h, Q, ast, 0.0, tol, offset, True)
    # Green identity: dv/da6=-Q^2/(horizon-to-boundary flux)*3 integral(phi^6/r^2)dr.
    # Evaluate a6=1 independently here and retain the integral as a separate check.
    shifted = hierarchy(mu, h, Q, ast, 1.0, tol, offset)
    slope = shifted["v"] - tuned["v"]
    from scipy.integrate import quad

    integral = (
        quad(
            lambda u: float(tuned["sol"].sol(u)[0]) ** 6,
            0,
            1,
            epsabs=2e-12,
            epsrel=2e-11,
        )[0]
        / h
    )
    slope_green = -Q * Q * integral / tuned["A"]
    grid = np.linspace(0, 1 / (1 + offset), 1001)
    minimum_mode = float(np.min(tuned["sol"].sol(grid)[0][1:]))
    del tuned["sol"]
    gap = 1 + 3 * h * h - (Q / h) ** 2
    return dict(
        mu=mu,
        h=h,
        tol=tol,
        offset=offset,
        Qc=Q,
        Mc=h * (1 + h * h) / 2 + Q * Q / (2 * h),
        Qc_over_Qext=Q / (h * math.sqrt(1 + 3 * h * h)),
        horizon_gap=gap,
        Tc=gap / (4 * math.pi * h),
        a_star=ast,
        c4=a["g"] - b["g"],
        v_a6_0=tuned["v"],
        v_a6_0p5=tuned["v"] + 0.5 * slope,
        v_a6_slope=slope,
        v_a6_slope_green=slope_green,
        a6_at_v_zero=-tuned["v"] / slope,
        zero_source_residual=tuned["j"],
        g_residual=tuned["g"],
        mass2=tuned["mass2"],
        mass4=tuned["mass4"],
        minimum_mode=minimum_mode,
        A=tuned["A"],
        seconds=time.monotonic() - started,
    )
