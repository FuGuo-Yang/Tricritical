"""Nonlinear inward integration and terminal logarithmic gradient."""

import math
from scipy.integrate import solve_ivp

from critical.flat import criticalRn
from background.flat import horizonState, invCoupling, tailTerms

def solveInterior(
    backgroundRow,
    couplings,
    useRefinedTolerances=False,
    *,
    integrationTolerance=None,
    horizonStart=None,
):
    """Continue a sourced exterior through the horizon to a redshift exit.

    Evolve (h/eps**2, J/eps, psi, chi) in x = ln(r_H/r) so the two small
    fluxes stay of order unity. In the asymptotic clock chi(infinity)=0,
    beta = J/h is sampled at chi = 60, 90;
    their relative drift diagnoses the remaining tail. The transfer law is
    cited from prior work; the supplement states its applicability checks.
    Optional integrationTolerance and horizonStart permit independent
    refinement without changing the stored physical background.
    """
    horizonScalar = backgroundRow["psi_H"]
    chargeRadiusRatio = backgroundRow["QH"]
    horizonOffset = (
        (2e-8 if useRefinedTolerances else 5e-8)
        if horizonStart is None
        else horizonStart
    )
    _, normalizedScalar, normalizedScalarDerivative, logRedshift, metricFactor = (
        horizonState(horizonScalar, chargeRadiusRatio, couplings, horizonOffset)
    )
    logRedshift -= backgroundRow["chi_inf"]
    horizonToRadius = 1 + horizonOffset
    metricFlux = math.exp(-logRedshift) * metricFactor / horizonToRadius
    scalarFlux = (
        math.exp(-logRedshift)
        * metricFactor
        * horizonScalar
        * normalizedScalarDerivative
    )

    def interiorRhs(inwardLogRadius, stateVector):
        scaledMetricFlux, scaledScalarFlux, scalarField, logRedshift = stateVector
        horizonToRadius = math.exp(inwardLogRadius)
        redshiftFactor = math.exp(-logRedshift)
        inverseCoupling, couplingDerivative, _ = invCoupling(scalarField, couplings)
        slope = scaledScalarFlux / (horizonScalar * scaledMetricFlux)
        return [
            redshiftFactor
            * (
                -1 / horizonToRadius
                + horizonToRadius
                * chargeRadiusRatio
                * chargeRadiusRatio
                * inverseCoupling
            )
            / horizonScalar**2,
            horizonToRadius
            * redshiftFactor
            * chargeRadiusRatio
            * chargeRadiusRatio
            * couplingDerivative
            / (2 * horizonScalar),
            slope,
            slope * slope,
        ]

    events = []
    for targetLogRedshift in [60.0, 90.0]:

        def redshiftEvent(
            inwardLogRadius, eventState, targetLogRedshift=targetLogRedshift
        ):
            return eventState[3] - targetLogRedshift

        redshiftEvent.direction = 1
        events.append(redshiftEvent)
    events[-1].terminal = True
    relativeTolerance = (
        (8e-13 if useRefinedTolerances else 4e-12)
        if integrationTolerance is None
        else integrationTolerance
    )
    solution = solve_ivp(
        interiorRhs,
        (math.log(horizonToRadius), 200),
        [
            metricFlux / horizonScalar**2,
            scalarFlux / horizonScalar,
            horizonScalar * normalizedScalar,
            logRedshift,
        ],
        method="DOP853",
        rtol=relativeTolerance,
        atol=0.002 * relativeTolerance,
        events=events,
    )
    if not solution.success or any(
        len(eventTimes) != 1 for eventTimes in solution.t_events
    ):
        raise RuntimeError("Interior did not reach chi=90")
    slopes = [
        eventStates[0, 1] / (horizonScalar * eventStates[0, 0])
        for eventStates in solution.y_events
    ]
    transmissionCoefficient = criticalRn(couplings[0])["b"]
    samples = []
    for times, states, beta in zip(solution.t_events, solution.y_events, slopes):
        x = times[0]
        f, j, psi, chi = states[0]
        r = math.exp(-x)  # r_H = 1
        a2, a4, a6 = couplings[:3]
        z = a2 * psi**2 + a4 * psi**4 + a6 * psi**6
        dz = 2 * a2 * psi + 4 * a4 * psi**3 + 6 * a6 * psi**5
        if len(couplings) == 4:
            shape, derivative = tailTerms(psi)[:2]
            z += couplings[3] * shape
            dz += couplings[3] * derivative
        # Cap ln Z only in the upper bound to avoid underflow in the diagnostic.
        electric = chargeRadiusRatio**2 * math.exp(-chi - min(z, 500.0)) / r
        samples.append(dict(
            x=x, chi=chi, delta_chi=chi + backgroundRow["chi_inf"], beta=beta,
            positive_scalar_negative_fluxes=bool(psi > 0 and f < 0 and j < 0),
            h_relative_bound=(math.exp(-chi)*r + electric) / abs(f*horizonScalar**2),
            J_relative_bound=electric*abs(dz) / (2*abs(j*horizonScalar)),
        ))
    return dict(
        beta=slopes[-1],
        tail_samples=samples,
        gain=transmissionCoefficient * horizonScalar * slopes[-1],
        tail_drift=abs(slopes[-1] / slopes[0] - 1),
    )
