"""Repeat the inward integration in log(-N), -r psi' and psi."""

import math

from scipy.integrate import solve_ivp


def integrate_metric(r_h, charge, epsilon, couplings, cosmological_constant):
    """Start afresh inside a simple horizon, without using either flux.

    Only horizon data and couplings are passed in. Set x=ln(r_H/r), k=-r psi',
    F=1-Lambda r^2-Q^2 Y/r^2, W=Q^2 Y_{,psi}/(2r^2). The Einstein and scalar
    equations give N_x=N(1+k^2)-F, k_x=(W+kF)/N and psi_x=k. A separate
    regular horizon series starts the integration at x=2e-7.
    """
    a2, a4, a6 = couplings
    lam = cosmological_constant

    def sources(field, x):
        r = r_h * math.exp(-x)
        slope = 2*a2*field + 4*a4*field**3 + 6*a6*field**5
        electric = (charge/r)**2 * math.exp(-a2*field**2 - a4*field**4 - a6*field**6)
        return 1 - lam*r*r - electric, -0.5*electric*slope, electric, slope

    F, W, electric, slope = sources(epsilon, 0.)
    if F <= 0:
        raise ArithmeticError("A nonextremal outer horizon is required")
    k = -W/F
    # Horizon x derivatives. Regularity cancels W + k F at x=0.
    Fx = 2*lam*r_h**2 - 2*electric + electric*slope*k
    W_x = 2*W + 0.5*electric*k*(slope**2 - 2*a2 - 12*a4*epsilon**2 - 30*a6*epsilon**4)
    k_x = -(W_x + k*Fx)/(2*F)
    x0 = 2e-7
    N = -x0*F - 0.5*x0**2*(F*(1 + k*k) + Fx)
    initial = (math.log(-N), k + x0*k_x, epsilon + x0*k + 0.5*k_x*x0*x0)

    def rhs(t, y):
        log_N, gradient, field = y
        x = math.exp(t)
        inverse_N = -math.exp(-log_N)
        f, w, _, _ = sources(field, x)
        return (x*(1 + gradient**2 - f*inverse_N),
                x*inverse_N*(w + gradient*f), x*gradient)

    # t = ln x resolves the horizon and the subsequent transition.
    times = [math.log(power * math.log(10)) for power in (2, 4, 8, 12)]
    solution = solve_ivp(rhs, (math.log(x0), times[-1]), initial, method="RK45",
                         rtol=1e-11, atol=2e-14, t_eval=times, max_step=.035)
    if not solution.success or solution.y.shape != (3, 4):
        raise ArithmeticError(f"Metric integration failed: {solution.message}")
    slope_N = (solution.y[0, 3] - solution.y[0, 1])/(8*math.log(10))
    return float(solution.y[1, -1]), float(2/(2 + slope_N))


def check_metric(family):
    """Check every equilibrium in one family using the metric equations."""
    flat = family["boundary"] == "flat"
    cal = family["calibration"]
    for row in family["rows"]:
        if flat:
            radius, charge = 1/row["exterior"]["massH"], row["Q"]
        else:
            u = row["coexistence"]["u"]
            radius, charge = u["h"], u["Q"]
        couplings = (cal["a2"], cal["a_star"] + row["d"], cal["a6"])
        beta, p = integrate_metric(radius, charge, row["epsilon_u"], couplings,
                                   0. if flat else -3.)
        db = abs(beta/row["beta"] - 1)
        dp = abs(p/row["p"] - 1)
        if not (db < 1e-7 and dp < 1e-7):
            raise ArithmeticError("Metric and flux integrations disagree")
        row["metric_check"] = dict(beta_rk45=beta, p_rk45=p,
                                   beta_rk45_relative_difference=db,
                                   p_rk45_relative_difference=dp)
