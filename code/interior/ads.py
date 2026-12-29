"""AdS inward integration in scaled fluxes."""

import math
from interior.sampling import integrate

from background.ads import horizon, coupling


def interior(b, tol=2e-12, offset=2e-7):
    """Integrate the AdS interior to r/r_H = 10^-12 in units L=1.

    Use the horizon clock and convert recorded fluxes and chi to boundary
    time. Return the gradient, the metric estimate of p and radial samples.
    """
    e, h, Q = b["e"], b["h"], b["Q"]
    c = b["c"]
    y0, D, N2 = horizon(e, h, Q, c, -offset)
    r = h * (1 - offset)
    m, v, f, chi = y0
    # F=r N exp(-chi), J=-r^2 N exp(-chi) psi_r. Both are negative inside.
    N = D * (-h * offset) + 0.5 * N2 * (h * offset) ** 2
    F = r * N * math.exp(-chi)
    J = -e * f

    def rhs(x, y):
        Fscaled, Jscaled, p, chi = y
        r = h * math.exp(-x)
        ex = math.exp(-chi)
        Y, Yp, _ = coupling(p, *c)
        beta = Jscaled / (e * Fscaled)
        return [
            ex * (-r - 3 * r**3 + Q * Q * Y / r) / e**2,
            ex * Q * Q * Yp / (2 * r * e),
            beta,
            beta * beta,
        ]

    return integrate(
        rhs, -math.log(1 - offset), [F / e**2, J / e, e * v, chi], tol,
        epsilon=e, r_h=h, chi_h=-b["chi_inf"], flux_scale=math.exp(b["chi_inf"]),
        chi_shift=-b["chi_inf"],
    )
