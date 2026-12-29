"""Continue four interiors with unrestricted exponents and a separate RK4 solver."""

from mpmath import mp


def _continue(row, boundary, couplings, steps):
    """Compare the deep interior with DOP853 at the same three later radii."""
    data = row["interior"]
    samples = data["tail_samples"]
    if tuple(s["r_over_rH"] for s in samples) != (1e-2, 1e-4, 1e-8, 1e-12):
        raise ValueError("The precision check requires the four publication radii")
    if boundary == "flat":
        exterior = row["exterior"]
        radius = 1 / mp.mpf(float(exterior["massH"]))
        charge = radius * mp.mpf(float(exterior["QH"]))
        Lambda = 0
    else:
        exterior = row["coexistence"]["u"]
        radius = mp.mpf(float(exterior["h"]))
        charge = mp.mpf(float(exterior["Q"]))
        Lambda = -3

    a2, a4, a6 = (mp.mpf(float(a)) for a in couplings)
    start = samples[0]
    h0, j0, psi, chi = (mp.mpf(float(start[k])) for k in ("h", "J", "psi", "chi"))
    # Accumulate changes to h and J separately to retain small increments.
    y = (mp.zero, mp.zero, psi, chi)

    def rhs(x, state):
        dh, dj, field, redshift = state
        r = radius * mp.exp(-x)
        beta = (j0 + dj) / (h0 + dh)
        z = a2 * field**2 + a4 * field**4 + a6 * field**6
        dz = 2 * a2 * field + 4 * a4 * field**3 + 6 * a6 * field**5
        lapse = mp.exp(-redshift)
        inverse_coupling = mp.exp(-z)
        if not (lapse > 0 and inverse_coupling > 0):
            raise ArithmeticError("Exponential underflow during the precision check")
        electric = charge**2 * inverse_coupling / r
        return (lapse * (-r + Lambda * r**3 + electric),
                -lapse * dz * electric / 2, beta, beta**2)

    # The initial point is x = 2 ln 10. Equal steps put checkpoints at
    # x = 4, 8 and 12 times ln 10, without interpolation.
    x0 = 2 * mp.log(10)
    dx = 10 * mp.log(10) / steps
    checkpoints = dict(zip((steps // 5, 3 * steps // 5, steps), samples[1:]))
    differences = {"beta": 0., "psi": 0., "chi": 0.}
    for i in range(1, steps + 1):
        x = x0 + (i - 1) * dx
        k1 = rhs(x, y)
        k2 = rhs(x + dx / 2, tuple(v + dx * k / 2 for v, k in zip(y, k1)))
        k3 = rhs(x + dx / 2, tuple(v + dx * k / 2 for v, k in zip(y, k2)))
        k4 = rhs(x + dx, tuple(v + dx * k for v, k in zip(y, k3)))
        y = tuple(v + dx * (a + 2*b + 2*c + d) / 6
                  for v, a, b, c, d in zip(y, k1, k2, k3, k4))
        if i in checkpoints:
            h, j = h0 + y[0], j0 + y[1]
            log_n = mp.log(abs(h) / radius) + x0 + i * dx + y[3]
            if i == steps // 5:
                first_log_n = log_n
            for key, value in (("beta", j / h), ("psi", y[2]), ("chi", y[3])):
                diff = abs(value / float(checkpoints[i][key]) - 1)
                differences[key] = max(differences[key], float(diff))

    p_metric = 2 / (2 + (log_n - first_log_n) / (8 * mp.log(10)))
    relative = abs(p_metric / float(data["p_metric"]) - 1)
    if not max(*differences.values(), float(relative)) < 1e-10:
        raise ArithmeticError("The deep-radius integrations disagree")
    return dict(d=row["d"], steps=steps, digits=mp.dps,
                max_beta_relative=differences["beta"],
                max_psi_relative=differences["psi"],
                max_chi_relative=differences["chi"],
                p_metric_relative=float(relative),
                log10_redshift_end=float(-y[3] / mp.log(10)))


def check_precision(family):
    """Repeat the last ten decades in radius from shared data at r/r_H=0.01.

    Use 70 decimal digits and 500 or 1000 steps in ln(r_H/r). This tests
    the radial continuation, conditional on the initial double-precision
    fields. Each returned discrepancy is an absolute relative difference.
    """
    cal = family["calibration"]
    a2, a6, boundary = cal["a2"], cal["a6"], family["boundary"]
    distances = {
        ("flat", 1.5, 0.): (0.01, 0.0001),
        ("AdS", 1., 0.): (0.02, 0.0002),
    }.get((boundary, a2, a6), ())
    results = []
    with mp.workdps(70):
        for row in family["rows"]:
            if row["d"] in distances:
                couplings = (a2, cal["a_star"] + row["d"], a6)
                for steps in (500, 1000):
                    results.append(_continue(row, boundary, couplings, steps))
    return results
