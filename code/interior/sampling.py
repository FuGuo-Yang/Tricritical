"""Direct radial sampling of the scalar and metric inside the horizon."""

import math

from scipy.integrate import solve_ivp


RADII = (1e-2, 1e-4, 1e-8, 1e-12)
LOG_RADII = tuple(-math.log(radius) for radius in RADII)


def integrate(rhs, x0, initial, tol, epsilon, r_h, chi_h, flux_scale, chi_shift=0.0):
    """Integrate the nonlinear equations to r/r_H = 10^-12.

    The state is (h/epsilon^2, J/epsilon, psi, chi) in each solver's units.
    flux_scale converts h and J to M=1 or L=1 with chi(infinity)=0.
    The first two derivatives can underflow at large chi. We evaluate the
    same equations at all steps and store log|N| to avoid overflow in N.
    """
    sol = solve_ivp(
        rhs, (x0, LOG_RADII[-1]), initial, method="DOP853", rtol=tol,
        atol=0.002 * tol, max_step=0.25, t_eval=LOG_RADII,
    )
    if not sol.success or len(sol.t) != len(RADII):
        raise RuntimeError(f"Interior integration incomplete: {sol.message}")

    samples = []
    for radius, x, state in zip(RADII, sol.t, sol.y.T):
        f, j, psi, chi_raw = state
        chi = chi_raw + chi_shift
        h = f * epsilon**2 * flux_scale
        J = j * epsilon * flux_scale
        beta = j / (epsilon * f)
        delta_chi = chi - chi_h
        samples.append(dict(
            x=x, r_over_rH=radius, psi=psi, chi=chi, delta_chi=delta_chi,
            h=h, J=J, beta=beta, p=2 / (3 + beta**2),
            log_abs_N=math.log(abs(h) / (radius * r_h)) + chi,
            positive_scalar_negative_fluxes=bool(psi > 0 and h < 0 and J < 0),
        ))
    end = samples[-1]
    # |N| scales as r^(2-2/p). This finite difference uses the integrated
    # metric at two radii, with no input from the exterior prediction.
    first = samples[1]
    slope = (end["log_abs_N"] - first["log_abs_N"]) / (end["x"] - first["x"])
    p_metric = 2 / (2 + slope)
    return dict(
        beta=end["beta"], p=end["p"], eps_beta=epsilon * end["beta"],
        p_metric=p_metric, p_metric_relative_difference=p_metric / end["p"] - 1,
        beta_samples=[s["beta"] for s in samples],
        chi_samples=[s["delta_chi"] for s in samples], tail_samples=samples,
        tail_drift=max(abs(s["beta"] / end["beta"] - 1) for s in samples),
        x_exit=end["x"], r_exit=r_h * end["r_over_rH"], r_exit_over_h=end["r_over_rH"],
    )
