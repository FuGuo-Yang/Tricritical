"""AdS exterior perturbation equation and Wronskian matching."""

import math
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from background.ads import exterior, coupling

def background(b, u):
    """Evaluate mass and scaled scalar/flux/redshift from dense exterior output."""
    dm, v, f, chi = b["sol"].sol(u)
    h = b["h"]
    Q = b["Q"]
    e = b["e"]
    m = h * (1 + h * h) / 2 + Q * Q / (2 * h) * (1 - u) + e * e * dm
    return m, v, f, chi


def radial_potential(b, r):
    """Return N, chi, the master potential V, and scalar potential U at areal r."""
    h, e, Q = b["h"], b["e"], b["Q"]
    u = h / r
    m, v, f, chi = background(b, u)
    N = 1 - 2 * m / r + r * r
    p = e * v
    pr = e * f * math.exp(chi) / (r * r * N)
    Y, Yp, Ypp = coupling(p, *b["c"])
    B0 = 1 - N + 3 * r * r - Q * Q * Y / (r * r)
    U = (
        -2 * (1 + 3 * r * r - Q * Q * Y / r**2) * pr**2
        + 2 * Q * Q * Yp * pr / r**3
        + Q * Q * Ypp / (2 * r**4)
    )
    V = N * math.exp(-2 * chi) * (B0 / r**2 + U)
    return N, chi, V, U


def mismatch(b, omega, tol=2e-12, match_factor=1.4, return_solutions=False):
    """Match horizon-ingoing and boundary-normalizable logarithmic derivatives.

    omega is a positive growth rate in the horizon clock. The horizon side
    uses a Riccati equation. The boundary side factors out the normalizable
    falloff to avoid a singular large-radius endpoint."""
    h = b["h"]
    x0 = math.log(h * b["offset"])
    xm = math.log((match_factor - 1) * h)
    r0 = h + math.exp(x0)
    _, _, V0, _ = radial_potential(b, r0)
    D0 = omega + V0 / (b["D"] + 2 * omega)

    def rhs(x, y):
        r = h + math.exp(x)
        N, chi, V, _ = radial_potential(b, r)
        return [math.exp(x + chi) / N * (V + omega * omega - y[0] * y[0])]

    si = solve_ivp(
        rhs,
        (x0, xm),
        [D0],
        rtol=tol,
        atol=tol * 0.002,
        method="DOP853",
        dense_output=return_solutions,
    )
    if not si.success:
        raise RuntimeError("Inner Riccati pole")
    u0 = 1e-5
    f2 = (omega**2 * math.exp(2 * b["chi_inf"]) - 6) / (10 * h * h)

    def outer(u, y):
        m, v, f, chi = background(b, u)
        K = h * h + u * u - 2 * m * u**3 / h
        Y, _, _ = coupling(b["e"] * v, *b["c"])
        ex = math.exp(chi)
        mu = -(b["Q"] ** 2 * Y + b["e"] ** 2 * f * f * ex * ex * u * u / K) / (
            2 * h
        )
        chiq = b["e"] ** 2 * f * f * ex * ex * u**5 / (h * h * K * K)
        Ku = 2 * u - 6 * m * u * u / h - 2 * mu * u**3 / h
        A0 = Ku / K - chiq
        _, _, _, U = radial_potential(b, h / u)
        B = h * h * U / (u * u * K) + omega * omega * h * h * ex * ex / (K * K)
        return [y[1], -(4 / u + A0) * y[1] - (3 * A0 / u - B) * y[0]]

    so = solve_ivp(
        outer,
        (u0, 1 / match_factor),
        [1 + f2 * u0 * u0, 2 * f2 * u0],
        rtol=tol,
        atol=tol * 0.002,
        method="DOP853",
        dense_output=return_solutions,
    )
    u = 1 / match_factor
    N, chi, _, _ = radial_potential(b, h / u)
    Do = N * math.exp(-chi) * (-2 * u / h - u * u / h * so.y[1, -1] / so.y[0, -1])
    val = si.y[0, -1] - Do
    if return_solutions:
        return val, si, so
    return val


def growth(b, tol=2e-12, match_factor=1.4, root_tolerance=2e-13):
    """Find a growing-mode root and convert its rate to the boundary clock."""
    bb = exterior(
        b["e"], b["h"], b["Q"], b["c"], min(b["tol"], 2e-13), b["offset"], True
    )
    f0 = mismatch(bb, 0, tol, match_factor)
    if f0 >= 0:
        return dict(stable=True, mismatch_zero=f0)
    hi = 1e-6
    while mismatch(bb, hi, tol, match_factor) < 0:
        hi *= 4
        if hi > 10:
            raise RuntimeError("Growth root not bracketed")
    w = brentq(
        lambda w: mismatch(bb, w, tol, match_factor), 0, hi, xtol=root_tolerance, rtol=5e-10
    )
    return dict(
        stable=False,
        omega_horizon=w,
        Omega=w * math.exp(bb["chi_inf"]),
        mismatch_zero=f0,
        residual=mismatch(bb, w, tol, match_factor),
    )
