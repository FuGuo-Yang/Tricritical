"""AdS coupling, horizon expansion, exterior integration and fixed-mass shooting."""

import math
import numpy as np
from scipy.integrate import solve_ivp


def coupling(p, mu=1.0, a4=0.0, a6=0.0):
    """Return Y=1/Z and its first two scalar derivatives for c=(mu,a4,a6)."""
    s = mu * p * p + a4 * p**4 + a6 * p**6
    if s > 700:
        return 0.0, 0.0, 0.0
    if s < -600:
        raise ValueError("Unbounded inverse coupling")
    ds = 2 * mu * p + 4 * a4 * p**3 + 6 * a6 * p**5
    dds = 2 * mu + 12 * a4 * p * p + 30 * a6 * p**4
    y = math.exp(-s)
    return y, -ds * y, (ds * ds - dds) * y


def horizon(e, h, Q, c, offset):
    """Second-order horizon data in relative offset. e=psi_H, h=r_H, Q=charge.

    Return the scaled scalar, flux and mass series, N_r(r_H), and N_rr(r_H).
    The horizon clock has chi_H=0. A negative offset starts inside."""
    Y, Yp, Ypp = coupling(e, *c)
    D = (1 + 3 * h * h - Q * Q * Y / h**2) / h
    if D <= 0:
        raise ValueError("Nonouter horizon")
    p = Q * Q * Yp / (2 * h**4 * D)
    pn = p / e if e else -c[0] * Q * Q / (h**4 * D)
    N2 = (
        -2 * D / h
        + 6
        - Q * Q * Yp * p / h**3
        + 2 * Q * Q * Y / h**4
        - h * D * p * p
    )
    Ypn = Yp / e if e else -2 * c[0]
    p2n = (
        Q * Q / 2 * (Ypp * pn / h**4 - 4 * Ypn / h**5)
        - (2 * D / h + N2 + D * h * p * p) * pn
    ) / (2 * D)
    m1 = Q * Q * Y / (2 * h * h)
    m2 = 0.5 * (h * h * D * p * p + Q * Q * Yp * p / h**2 - 2 * Q * Q * Y / h**3)
    chi1 = -h * p * p
    chi2 = -p * p - 2 * h * p * e * p2n
    f1 = Q * Q * Ypn / (2 * h * h)
    f2 = Q * Q / 2 * (Ypp * pn / h**2 - 2 * Ypn / h**3 - chi1 * Ypn / h**2)
    dr = h * offset
    return (
        [
            h * (1 + h * h) / 2 + m1 * dr + 0.5 * m2 * dr * dr,
            1 + pn * dr + 0.5 * p2n * dr * dr,
            f1 * dr + 0.5 * f2 * dr * dr,
            chi1 * dr + 0.5 * chi2 * dr * dr,
        ],
        D,
        N2,
    )


def exterior(e, h, Q, c=(1.0, 0.0, 0.0), tol=2e-12, offset=2e-7, dense=False):
    """Solve a spherical exterior on u=r_H/r in units L=1.

    The state is ((m-m_RN)/e^2, psi/e, r^2*N*exp(-chi)*psi_r/e, chi).
    The e=0 branch evaluates the continuous linear limit. Returned J is the
    source psi_0, response is B, and dense=True retains the ODE solution."""
    y0, D, N2 = horizon(e, h, Q, c, offset)
    # Evolve (m-m_RN)/eps^2 to avoid subtracting two O(1) masses at coexistence.
    Y, Yp, _ = coupling(e, *c)
    yn = (
        math.expm1(-(c[0] * e * e + c[1] * e**4 + c[2] * e**6)) / e**2
        if e
        else -c[0]
    )
    ypn = Yp / e if e else -2 * c[0]
    pn = Q * Q * ypn / (2 * h**4 * D)
    dr = h * offset
    y0[0] = (
        Q * Q * yn / (2 * h * h) * dr
        + 0.25
        * (h * h * D * pn * pn + Q * Q * ypn * pn / h**2 - 2 * Q * Q * yn / h**3)
        * dr
        * dr
    )

    def rhs(u, y):
        dm, v, f, chi = y
        m = h * (1 + h * h) / 2 + Q * Q / (2 * h) * (1 - u) + e * e * dm
        K = h * h + u * u - 2 * m * u**3 / h
        Y, Yp, _ = coupling(e * v, *c)
        Yn = Yp / e if e else -2 * c[0] * v
        yd = (
            math.expm1(
                -(c[0] * (e * v) ** 2 + c[1] * (e * v) ** 4 + c[2] * (e * v) ** 6)
            )
            / e**2
            if e
            else -c[0] * v * v
        )
        ex = math.exp(chi)
        return [
            -(Q * Q * yd + f * f * ex * ex * u * u / K) / (2 * h),
            -f * ex * u * u / (h * K),
            -Q * Q * Yn / (2 * h * ex),
            e * e * f * f * ex * ex * u**5 / (h * h * K * K),
        ]

    sol = solve_ivp(
        rhs,
        (1 / (1 + offset), 0),
        y0,
        method="DOP853",
        rtol=tol,
        atol=tol * 0.002,
        dense_output=dense,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    dm, j, f, chi = sol.y[:, -1]
    m = h * (1 + h * h) / 2 + Q * Q / (2 * h) + e * e * dm
    result = dict(
        e=e,
        h=h,
        Q=Q,
        M=m,
        J=e * j,
        j=j,
        chi_inf=chi,
        response=-e * f * math.exp(chi) / 3,
        T=D * math.exp(chi) / (4 * math.pi),
        c=list(c),
        D=D,
        offset=offset,
        tol=tol,
        mass_correction=e * e * dm,
        mass_correction_scaled=dm,
    )
    if dense:
        result["sol"] = sol
    return result


def fixed_mass(
    e, Q, c, M, h0=1.0, tol=2e-12, offset=2e-7, dense=False, reference=None
):
    """Adjust r_H at fixed horizon scalar and Q to enforce the specified mass.

    The optional RN reference evaluates a factored mass difference, avoiding
    cancellation near coexistence. Dense output uses the converged horizon."""
    h = h0
    for k in range(15):
        b = exterior(e, h, Q, c, tol, offset)
        if reference is None:
            err = b["M"] - M
        else:
            hc, qc = reference
            err = (
                (h - hc)
                * ((1 + h * h + h * hc + hc * hc) / 2 - qc * qc / (2 * h * hc))
                + (Q - qc) * (Q + qc) / (2 * h)
                + b["mass_correction"]
            )
        if abs(err) < (max(4e-15, tol * 0.03) if reference is None else 3e-18):
            break
        # RN derivative is an accurate preconditioner near bifurcation.
        derivative = (1 + 3 * h * h - Q * Q / h**2) / 2
        step = err / derivative
        if abs(step) < 2 * np.spacing(h):
            break
        newh = h - np.clip(step, -0.015, 0.015)
        if newh == h:
            break
        h = newh
    else:
        raise RuntimeError("Fixed mass did not converge")
    return exterior(e, h, Q, c, tol, offset, dense)
