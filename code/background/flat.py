"""Asymptotically flat EMS background, source shooting and fixed-mass thermodynamics.
All parameters and results are computed in this process; no data files are read."""

import math
from functools import lru_cache
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

radialOuterRadius = 1e12

class RadialSolution:
    """Dense solution in areal radius R=r/r_H, stepped in log(R).

    Scaled gradient components are P=-R**2*d(psi/eps)/dR and
    W=-R**2*dw/dR. Their finite asymptotic limits avoid differentiating
    a small 1/R tail. Reciprocal radius appears only in coefficients.
    """

    def __init__(self, solution, scaledRhs, outerRadius):
        self._solution = solution
        self.success = solution.success
        self.message = solution.message
        self.y = solution.y.copy()
        self.outerRadius = outerRadius
        self._endpoint = solution.y[:, -1]
        self._tail = np.asarray(scaledRhs(0.0, self._endpoint))
        self.boundary = self._endpoint - self._tail / outerRadius
        self.y[:, -1] = self.boundary

    def atRadius(self, radius):
        samples = np.asarray(radius, dtype=float)
        scalar = samples.ndim == 0
        samples = np.atleast_1d(samples)
        values = np.empty((len(self.boundary), len(samples)))
        inside = samples <= self.outerRadius
        if np.any(inside):
            values[:, inside] = self._solution.sol(np.log(samples[inside]))
        if np.any(~inside):
            values[:, ~inside] = (
                self.boundary[:, None]
                + self._tail[:, None] / samples[None, ~inside]
            )
        return values[:, 0] if scalar else values


def integrateRadial(scaledRhs, radiusSpan, initialState, **options):
    """Integrate dy/dln(R)=-(1/R)F(1/R,y), F=-R**2*dy/dR.

    The independent variable is log areal radius, not inverse radius.
    For an infinite endpoint, integrate to R=1e12 and remove the analytic
    1/R tail. Its omitted terms are O(R^-2); outer-radius changes are
    checked separately. Existing Taylor coefficients use the scaled
    radial derivative F and do not define an additional coordinate.
    """
    start, end = radiusSpan
    infinite = not math.isfinite(end)
    outerRadius = radialOuterRadius if infinite else end
    options.pop("dense_output", None)
    solution = solve_ivp(
        lambda logRadius, fields: -math.exp(-logRadius)
        * np.asarray(scaledRhs(math.exp(-logRadius), fields)),
        (math.log(start), math.log(outerRadius)),
        initialState,
        dense_output=True,
        **options,
    )
    if infinite:
        return RadialSolution(solution, scaledRhs, outerRadius)
    solution.atRadius = lambda radius: solution.sol(np.log(radius))
    return solution


def radialProjection(integrand, **options):
    """Integrate f(R)/R**2 dR on [1,infinity] with log-radius quadrature."""
    return quad(lambda x: math.exp(-x) * integrand(math.exp(x)), 0, 35, **options)


def tailTerms(scalarField):
    """Return psi^8/(1+psi^2) and its first three scalar derivatives."""
    square = scalarField * scalarField
    denominator = 1 + square
    return (
        square**4 / denominator,
        2 * scalarField * square**3 * (4 + 3 * square) / denominator**2,
        2 * square**3 * (28 + 39 * square + 15 * square**2) / denominator**3,
        24
        * scalarField**5
        * (14 + 26 * square + 19 * square**2 + 5 * square**3)
        / denominator**4,
    )


def invCoupling(scalarField, couplings):
    """Return (Y, dY/dpsi, d2Y/dpsi2), where Y = 1/Z.

    ``couplings`` is (mu, a4, a6), optionally followed by gamma multiplying
    psi^8/(1+psi^2) in ln Z for the static/radial shape check. The large-positive
    exponent branch avoids underflow; it does not clip a growing coupling.
    """
    quadraticCoupling, quarticCoupling, sexticCoupling = couplings[:3]
    logCoupling = (
        quadraticCoupling * scalarField**2
        + quarticCoupling * scalarField**4
        + sexticCoupling * scalarField**6
    )
    shapeCoupling = couplings[3] if len(couplings) == 4 else 0.0
    if shapeCoupling:
        shapeTerms = tailTerms(scalarField)
        logCoupling += shapeCoupling * shapeTerms[0]
    if logCoupling > 745:
        return 0.0, 0.0, 0.0
    logCouplingDerivative = (
        2 * quadraticCoupling * scalarField
        + 4 * quarticCoupling * scalarField**3
        + 6 * sexticCoupling * scalarField**5
    )
    logCouplingSecondDerivative = (
        2 * quadraticCoupling
        + 12 * quarticCoupling * scalarField**2
        + 30 * sexticCoupling * scalarField**4
    )
    if shapeCoupling:
        logCouplingDerivative += shapeCoupling * shapeTerms[1]
        logCouplingSecondDerivative += shapeCoupling * shapeTerms[2]
    inverseCoupling = math.exp(-logCoupling)
    return (
        inverseCoupling,
        -logCouplingDerivative * inverseCoupling,
        (
            logCouplingDerivative * logCouplingDerivative
            - logCouplingSecondDerivative
        )
        * inverseCoupling,
    )


def horizonSeries(horizonScalar, chargeRadiusRatio, couplings):
    """Compute the regular second-order horizon series using D=-R^2*d/dR.

    Here chargeRadiusRatio is Q/r_H, horizonScalar is psi_H, and
    normalizedScalar is psi/psi_H. The formulas use eps = psi_H.
    The horizon scalar must be nonzero; the scalar-free RN branch is handled separately.
    """
    inverseCoupling, couplingDerivative, couplingSecondDerivative = invCoupling(
        horizonScalar, couplings
    )
    horizonMetricDerivative = (
        chargeRadiusRatio * chargeRadiusRatio * inverseCoupling - 1
    )
    if horizonMetricDerivative >= 0:
        raise ValueError(
            "The scaled derivative D N must be negative at the nonextremal outer horizon."
        )
    normalizedScalarDerivative = (
        chargeRadiusRatio
        * chargeRadiusRatio
        * couplingDerivative
        / (2 * horizonScalar * horizonMetricDerivative)
    )
    horizonMassDerivative = (
        -0.5 * chargeRadiusRatio * chargeRadiusRatio * inverseCoupling
    )
    horizonMassSecondDerivative = -0.5 * (
        chargeRadiusRatio
        * chargeRadiusRatio
        * couplingDerivative
        * horizonScalar
        * normalizedScalarDerivative
        + horizonMetricDerivative
        * horizonScalar**2
        * normalizedScalarDerivative
        * normalizedScalarDerivative
    )
    normalizedScalarSecondDerivative = (
        (
            0.5 * chargeRadiusRatio * chargeRadiusRatio * couplingSecondDerivative
            - 2 * chargeRadiusRatio * chargeRadiusRatio * inverseCoupling
            - chargeRadiusRatio
            * chargeRadiusRatio
            * couplingDerivative
            * horizonScalar
            * normalizedScalarDerivative
        )
        * normalizedScalarDerivative
        / (2 * horizonMetricDerivative)
    )
    return (
        horizonMetricDerivative,
        horizonMassDerivative,
        horizonMassSecondDerivative,
        normalizedScalarDerivative,
        normalizedScalarSecondDerivative,
    )


def horizonState(horizonScalar, chargeRadiusRatio, couplings, signedHorizonOffset):
    """Evaluate horizon data at signedHorizonOffset = 1/R - 1.

    A negative offset starts the exterior; a positive one starts the interior.
    Returns (m, v, -R^2 dv/dR, chi, N), with N = 1 - 2*m/R.
    """
    (
        horizonMetricDerivative,
        horizonMassDerivative,
        horizonMassSecondDerivative,
        horizonScalarDerivative,
        horizonScalarSecondDerivative,
    ) = horizonSeries(horizonScalar, chargeRadiusRatio, couplings)
    massHorizon = (
        0.5
        + horizonMassDerivative * signedHorizonOffset
        + 0.5
        * horizonMassSecondDerivative
        * signedHorizonOffset
        * signedHorizonOffset
    )
    normalizedScalar = (
        1
        + horizonScalarDerivative * signedHorizonOffset
        + 0.5
        * horizonScalarSecondDerivative
        * signedHorizonOffset
        * signedHorizonOffset
    )
    normalizedScalarDerivative = (
        horizonScalarDerivative
        + horizonScalarSecondDerivative * signedHorizonOffset
    )
    logRedshift = horizonScalar**2 * (
        horizonScalarDerivative * horizonScalarDerivative * signedHorizonOffset
        + 0.5
        * (
            horizonScalarDerivative * horizonScalarDerivative
            + 2 * horizonScalarDerivative * horizonScalarSecondDerivative
        )
        * signedHorizonOffset
        * signedHorizonOffset
    )
    # Evaluate N without subtracting two nearly equal numbers at the horizon.
    metricFactor = (
        horizonMetricDerivative * signedHorizonOffset
        + (-2 * horizonMassDerivative - horizonMassSecondDerivative)
        * signedHorizonOffset
        * signedHorizonOffset
        - horizonMassSecondDerivative * signedHorizonOffset**3
    )
    return (
        massHorizon,
        normalizedScalar,
        normalizedScalarDerivative,
        logRedshift,
        metricFactor,
    )


def solveExterior(
    horizonScalar, chargeRadiusRatio, couplings, relativeTolerance, horizonOffset
):
    """Integrate the sourced exterior from the horizon to R = infinity.

    The evolved state is (m, v, -R^2 dv/dR, chi), with psi = eps*v.
    Return its boundary values in horizon units and the chi_H = 0 gauge.
    ``solveBranch`` later converts these to M = 1 and chi(infinity) = 0.
    """
    massHorizon, normalizedScalar, normalizedScalarDerivative, logRedshift, _ = (
        horizonState(horizonScalar, chargeRadiusRatio, couplings, -horizonOffset)
    )

    def exteriorRhs(horizonToRadius, stateVector):
        massHorizon, normalizedScalar, normalizedScalarDerivative, logRedshift = (
            stateVector
        )
        metricFactor = 1 - 2 * massHorizon * horizonToRadius
        inverseCoupling, couplingDerivative, _ = invCoupling(
            horizonScalar * normalizedScalar, couplings
        )
        return [
            -0.5
            * (
                chargeRadiusRatio * chargeRadiusRatio * inverseCoupling
                + metricFactor * horizonScalar**2 * normalizedScalarDerivative**2
            ),
            normalizedScalarDerivative,
            -(
                -2 * massHorizon
                + horizonToRadius
                * chargeRadiusRatio
                * chargeRadiusRatio
                * inverseCoupling
            )
            * normalizedScalarDerivative
            / metricFactor
            + chargeRadiusRatio
            * chargeRadiusRatio
            * couplingDerivative
            / (2 * horizonScalar * metricFactor),
            horizonToRadius * horizonScalar**2 * normalizedScalarDerivative**2,
        ]

    solution = integrateRadial(
        exteriorRhs,
        (1 / (1 - horizonOffset), math.inf),
        [massHorizon, normalizedScalar, normalizedScalarDerivative, logRedshift],
        method="DOP853",
        rtol=relativeTolerance,
        atol=0.005 * relativeTolerance,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y[:, -1]


@lru_cache(None)
def solveBranch(
    horizonScalar,
    targetChargeMassRatio,
    couplings=(1.0, 0.0, 0.0),
    useRefinedTolerances=False,
):
    """Shoot at fixed (psi_H, Q/M), allowing a nonzero boundary source.

    Return a dictionary in ADM units M = 1. In particular ``QH`` and
    ``massH`` retain horizon-unit values, while ``Qpsi``, ``T``, ``S``,
    and ``Pi = Qpsi/T`` use ADM normalization. A negative amplitude is
    obtained by the exact parity symmetry of the coupling.
    """
    if horizonScalar < 0:
        backgroundRow = solveBranch(
            -horizonScalar, targetChargeMassRatio, couplings, useRefinedTolerances
        ).copy()
        for oddFieldKey in ["psi_H", "source", "Qpsi", "Pi"]:
            backgroundRow[oddFieldKey] = -backgroundRow[oddFieldKey]
        return backgroundRow
    rnChargeRadiusRatio = targetChargeMassRatio / (
        1 + math.sqrt(1 - targetChargeMassRatio * targetChargeMassRatio)
    )
    if horizonScalar == 0:
        massHorizon = (1 + rnChargeRadiusRatio * rnChargeRadiusRatio) / 2
        temperature = (
            (1 - rnChargeRadiusRatio * rnChargeRadiusRatio)
            * massHorizon
            / (4 * math.pi)
        )
        return dict(
            psi_H=0.0,
            QH=rnChargeRadiusRatio,
            massH=massHorizon,
            source=0.0,
            Qpsi=0.0,
            Pi=0.0,
            T=temperature,
            S=math.pi / massHorizon**2,
            q=targetChargeMassRatio,
            chi_inf=0.0,
        )
    relativeTolerance, horizonOffset = (
        (5e-14, 2e-8) if useRefinedTolerances else (3e-13, 5e-8)
    )

    def trialExterior(chargeRadiusRatio):
        return solveExterior(
            horizonScalar,
            chargeRadiusRatio,
            couplings,
            relativeTolerance,
            horizonOffset,
        )

    chargeRadiusRatio = brentq(
        lambda chargeRadiusRatio: chargeRadiusRatio
        / trialExterior(chargeRadiusRatio)[0]
        - targetChargeMassRatio,
        max(0.02, rnChargeRadiusRatio - 0.05),
        min(0.995, rnChargeRadiusRatio + 0.04),
        xtol=3e-15,
        rtol=9e-16,
    )
    massHorizon, normalizedScalar, normalizedScalarDerivative, logRedshift = (
        trialExterior(chargeRadiusRatio)
    )
    temperature = (
        (
            1
            - chargeRadiusRatio
            * chargeRadiusRatio
            * invCoupling(horizonScalar, couplings)[0]
        )
        * math.exp(logRedshift)
        * massHorizon
        / (4 * math.pi)
    )
    scalarCharge = horizonScalar * normalizedScalarDerivative / massHorizon
    return dict(
        psi_H=horizonScalar,
        QH=chargeRadiusRatio,
        massH=massHorizon,
        source=horizonScalar * normalizedScalar,
        Qpsi=scalarCharge,
        Pi=scalarCharge / temperature,
        T=temperature,
        S=math.pi / massHorizon**2,
        q=chargeRadiusRatio / massHorizon,
        chi_inf=logRedshift,
    )
