"""Nonlinear inward integration and terminal logarithmic gradient."""

import math
from interior.sampling import integrate

from background.flat import horizonState, invCoupling


def solveInterior(
    backgroundRow,
    couplings,
    useRefinedTolerances=False,
    *,
    integrationTolerance=None,
    horizonStart=None,
):
    """Integrate the flat interior to r/r_H = 10^-12 in the boundary clock.

    Convert horizon-unit fluxes to M=1. Use integrationTolerance and
    horizonStart to change the controls at a fixed physical equilibrium.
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

    relativeTolerance = (
        (8e-13 if useRefinedTolerances else 4e-12)
        if integrationTolerance is None
        else integrationTolerance
    )
    radius = 1 / backgroundRow["massH"]
    return integrate(
        interiorRhs, math.log(horizonToRadius),
        [metricFlux / horizonScalar**2, scalarFlux / horizonScalar,
         horizonScalar * normalizedScalar, logRedshift],
        relativeTolerance, epsilon=horizonScalar, r_h=radius,
        chi_h=-backgroundRow["chi_inf"], flux_scale=radius,
    )
