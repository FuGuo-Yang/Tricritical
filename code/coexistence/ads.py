"""AdS coexistence, subtracted entropy potential and first-law integration."""

import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.polynomial.chebyshev import chebfit, chebder, chebval
from scipy.optimize import brentq, root

from background.ads import exterior, fixed_mass


def coexistence(cr, d, tol=2e-13, offset=2e-7):
    """Find equal-entropy RN/hairy states, then their intermediate saddle.

    The stored t key denotes the equal-entropy hairy state, not time.
    Both zero-source roots have the same conserved mass and charge."""
    c = (cr["mu"], cr["a_star"] + d, cr["a6"])
    gt = -cr["c4"] * d
    v = cr["v"]
    et0 = math.sqrt(-3 * gt / (4 * v))
    qshift = 3 * gt * gt / (16 * v * cr["source_Q_slope"])

    def rn_radius(Q):
        hc, qc = cr["h"], cr["Qc"]

        def diff(dh):
            hh = hc + dh
            return dh * (
                (1 + hh * hh + hh * hc + hc * hc) / 2 - qc * qc / (2 * hh * hc)
            ) + (Q - qc) * (Q + qc) / (2 * hh)

        return hc + brentq(diff, -0.02 * hc, 0.02 * hc, xtol=1e-18)

    # At equal entropy the hairy eq state and RN have the same areal horizon.
    # Divide mass difference by eps^4 to resolve the small coexistence signal.
    def objective(x):
        et = et0 * x[0]
        Q = cr["Qc"] + qshift * x[1]
        h = rn_radius(Q)
        b = exterior(et, h, Q, c, tol, offset)
        return [b["j"] / d**2, b["mass_correction_scaled"] / et**2]

    def jac(x):
        steps = [1e-4, 2e-3]
        ans = np.empty((2, 2))
        for i, s in enumerate(steps):
            dx = np.zeros(2)
            dx[i] = s
            ans[:, i] = (
                np.array(objective(x + dx)) - np.array(objective(x - dx))
            ) / (2 * s)
        return ans

    rr = root(objective, [1.0, 1.0], jac=jac, tol=1e-7)
    if np.linalg.norm(objective(rr.x)) > 2e-6:
        raise RuntimeError(str(rr))
    et = et0 * rr.x[0]
    Q = cr["Qc"] + qshift * rr.x[1]
    bt = fixed_mass(
        et, Q, c, cr["Mc"], cr["h"], tol, offset, reference=(cr["h"], cr["Qc"])
    )
    eu = brentq(
        lambda e: fixed_mass(
            e, Q, c, cr["Mc"], cr["h"], tol, offset, reference=(cr["h"], cr["Qc"])
        )["j"],
        0.2 * et,
        0.9 * et,
        xtol=1e-12,
    )
    bu = fixed_mass(
        eu, Q, c, cr["Mc"], cr["h"], tol, offset, reference=(cr["h"], cr["Qc"])
    )
    rn_h = rn_radius(Q)

    def area_difference(state):
        # At the fixed-mass root, factor M_RN(h,Q) - M_RN(rn_h,Q)
        # as (h - rn_h)*factor and solve for the tiny radius shift.
        h = state["h"]
        factor = (1 + h*h + h*rn_h + rn_h*rn_h - Q*Q/(h*rn_h)) / 2
        delta_h = -state["mass_correction"] / factor
        return math.pi * delta_h * (h + rn_h)

    return dict(
        d=d,
        t=bt,
        u=bu,
        rn_h=rn_h,
        coexistence_residual=objective(rr.x),
        entropy_t_minus_rn=area_difference(bt),
        entropy_u_minus_rn=area_difference(bu),
    )


def potential_sample(eps, charge, couplings, rn_h, tol, offset):
    """Solve fixed mass relative to the equal-mass RN horizon without cancellation.

    Retain delta r_H separately from r_H. Its factored mass equation and
    pi * delta r_H * (2 r_RN + delta r_H) avoid subtracting O(1) entropies.
    """
    if eps == 0:
        return dict(
            e=0.0,
            h=rn_h,
            delta_h=0.0,
            J=0.0,
            Pi=0.0,
            entropy_difference=0.0,
            potential=0.0,
            mass_residual=0.0,
        )
    delta_h = 0.0
    for _ in range(16):
        h = rn_h + delta_h
        b = exterior(eps, h, charge, couplings, tol, offset)
        factor = (1 + h * h + h * rn_h + rn_h * rn_h) / 2 - charge * charge / (
            2 * h * rn_h
        )
        updated = -b["mass_correction"] / factor
        # Below this level r_H is already represented at machine precision.
        # The remaining factored mass residual is retained for verification.
        if abs(updated - delta_h) < 1e-18:
            delta_h = updated
            break
        delta_h = updated
    else:
        # The fixed-point iteration can alternate between adjacent floating-
        # point radii. Keep the factored shift and report its mass residual.
        if abs(h - (rn_h + delta_h)) > math.ulp(h):
            raise RuntimeError("Factored fixed-mass iteration did not converge")
    h = rn_h + delta_h
    b = exterior(eps, h, charge, couplings, tol, offset)
    factor = (1 + h * h + h * rn_h + rn_h * rn_h) / 2 - charge * charge / (
        2 * h * rn_h
    )
    ds = math.pi * delta_h * (2 * rn_h + delta_h)
    pi = 3 * b["response"] / b["T"]
    return dict(
        e=float(eps),
        h=h,
        delta_h=delta_h,
        J=b["J"],
        Pi=pi,
        entropy_difference=ds,
        potential=b["J"] * pi - ds,
        mass_residual=delta_h * factor + b["mass_correction"],
        T=b["T"],
        B=b["response"],
    )


def first_law_check(eps, charge, couplings, rn_h, n):
    """Integrate Gamma(e)-Gamma(0) = integral J dPi independently of area.

    Chebyshev interpolation differentiates the smooth response. Gaussian
    quadrature integrates the product of the independently solved source
    and response derivative at the specified order.
    """
    nodes = np.cos(np.pi * np.arange(n + 1) / n)
    samples = [
        potential_sample(eps * (1 + t) / 2, charge, couplings, rn_h, 5e-14, 2e-8)
        for t in nodes
    ]
    response_coeff = chebfit(nodes, [s["Pi"] for s in samples], n)
    derivative_coeff = chebder(response_coeff)
    q, w = leggauss(n)
    sources = [
        potential_sample(eps * (1 + t) / 2, charge, couplings, rn_h, 5e-14, 2e-8)[
            "J"
        ]
        for t in q
    ]
    # dPi/dt already includes d eps/dt.
    return float(np.dot(w, np.array(sources) * chebval(q, derivative_coeff)))
