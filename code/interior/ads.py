"""AdS inward integration in scaled fluxes."""

import math
from scipy.integrate import solve_ivp

from background.ads import horizon, coupling

def interior(b, tol=2e-12, offset=2e-7):
    """Continue a hairy exterior to chi=90 using scaled interior fluxes.

    The state is (h_flux/e^2, J_flux/e, psi, chi), with x=log(r_H/r).
    Sample beta=J_flux/h_flux at chi-chi_H=45, 65, and 90 to check its drift.
    Return the endpoint values and bounds on both relative flux derivatives."""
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

    ev = []
    for target in [45.0, 65.0, 90.0]:

        def event(x, y, target=target):
            return y[3] - target

        event.direction = 1
        ev.append(event)
    ev[-1].terminal = True
    sol = solve_ivp(
        rhs,
        (-math.log(1 - offset), 100),
        [F / e**2, J / e, e * v, chi],
        rtol=tol,
        atol=tol * 0.002,
        method="DOP853",
        events=ev,
    )
    if not sol.success or len(sol.y_events[-1]) == 0:
        raise RuntimeError(sol.message)
    beta = [y[0, 1] / (e * y[0, 0]) for y in sol.y_events]
    rm = h * math.exp(-sol.t[-1])
    samples = []
    for times, states, slope in zip(sol.t_events, sol.y_events, beta):
        x = times[0]
        f, j, psi, chi = states[0]
        r = h * math.exp(-x)
        a2, a4, a6 = c
        z = a2 * psi**2 + a4 * psi**4 + a6 * psi**6
        dz = 2 * a2 * psi + 4 * a4 * psi**3 + 6 * a6 * psi**5
        # Bound the two contributions separately, even when exp(-z) underflows.
        electric = Q**2 * math.exp(-chi - min(z, 500.0)) / r
        samples.append(dict(
            x=x, chi=chi - b["chi_inf"], delta_chi=chi, beta=slope,
            positive_scalar_negative_fluxes=bool(psi > 0 and f < 0 and j < 0),
            h_relative_bound=(math.exp(-chi)*(r + 3*r**3) + electric) / abs(f*e**2),
            J_relative_bound=electric*abs(dz) / (2*abs(j*e)),
        ))
    return dict(
        beta=beta[-1],
        tail_samples=samples,
        beta_samples=beta,
        chi_samples=[45, 65, 90],
        tail_drift=abs(beta[-1] / beta[-2] - 1),
        eps_beta=e * beta[-1],
        p=2 / (beta[-1] ** 2 + 3),
        x_exit=sol.t[-1],
        r_exit=rm,
        r_exit_over_h=rm / h,
    )
