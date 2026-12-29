"""First-, third- and fifth-order zero-mode expansion on critical flat RN."""

import math
import numpy as np

from background.flat import integrateRadial, radialProjection
unitTaylorJet = np.array([1.0,0.0,0.0])

def jetMul(leftJet, rightJet):
    """Multiply Taylor jets and retain powers s**0 through s**2."""
    return np.convolve(leftJet, rightJet)[:3]


def jetShift(coefficients, powerShift=1):
    """Multiply a three-coefficient Taylor jet by s**n and truncate."""
    return np.r_[np.zeros(powerShift), coefficients[: 3 - powerShift]]


def jetDiv(numeratorJet, denominatorJet):
    """Divide Taylor jets recursively, assuming b[0] is nonzero."""
    quotientJet = np.zeros(3)
    for coefficientIndex in range(3):
        quotientJet[coefficientIndex] = (
            numeratorJet[coefficientIndex]
            - sum(
                denominatorJet[convolutionIndex]
                * quotientJet[coefficientIndex - convolutionIndex]
                for convolutionIndex in range(1, coefficientIndex + 1)
            )
        ) / denominatorJet[0]
    return quotientJet


def couplingJets(scalarJet, quadraticCoupling, quarticCoupling, sexticCoupling):
    """Return jets of Y, Y_psi/eps, and Y_psipsi for psi = eps*v."""
    scalarSquaredJet = jetMul(scalarJet, scalarJet)
    scalarCubedJet = jetMul(scalarSquaredJet, scalarJet)
    scalarFourthPowerJet = jetMul(scalarSquaredJet, scalarSquaredJet)
    scalarFifthPowerJet = jetMul(scalarFourthPowerJet, scalarJet)
    inverseCouplingJet = (
        unitTaylorJet
        - quadraticCoupling * jetShift(scalarSquaredJet)
        + (quadraticCoupling * quadraticCoupling / 2 - quarticCoupling)
        * jetShift(scalarFourthPowerJet, 2)
    )
    scaledCouplingDerivativeJet = (
        -2 * quadraticCoupling * scalarJet
        + (2 * quadraticCoupling * quadraticCoupling - 4 * quarticCoupling)
        * jetShift(scalarCubedJet)
        + (
            -(quadraticCoupling**3)
            + 6 * quadraticCoupling * quarticCoupling
            - 6 * sexticCoupling
        )
        * jetShift(scalarFifthPowerJet, 2)
    )
    couplingSecondDerivativeJet = (
        -2 * quadraticCoupling * unitTaylorJet
        + (6 * quadraticCoupling * quadraticCoupling - 12 * quarticCoupling)
        * jetShift(scalarSquaredJet)
        + (
            -5 * quadraticCoupling**3
            + 30 * quadraticCoupling * quarticCoupling
            - 30 * sexticCoupling
        )
        * jetShift(scalarFourthPowerJet, 2)
    )
    return (
        inverseCouplingJet,
        scaledCouplingDerivativeJet,
        couplingSecondDerivativeJet,
    )


def solveExteriorJets(
    chargeRadiusRatio,
    quadraticCoupling,
    quarticCoupling,
    sexticCoupling=0.0,
    useRefinedTolerances=False,
):
    """Integrate the exterior variational hierarchy through fifth scalar order.

    Each of (m, v, -R^2 dv/dR, chi) carries three coefficients in s = eps**2.
    Returns coefficient diagnostics and the dense ODE solution. The
    endpoint u5(infinity) and a Green projection using only lower-order fields
    independently evaluate the quintic source coefficient.
    """
    horizonOffset = 2e-8 if useRefinedTolerances else 5e-8
    relativeTolerance = 4e-14 if useRefinedTolerances else 2e-13
    inverseCouplingJet, scaledCouplingDerivativeJet, couplingSecondDerivativeJet = (
        couplingJets(
            unitTaylorJet, quadraticCoupling, quarticCoupling, sexticCoupling
        )
    )
    horizonMetricDerivativeJet = (
        chargeRadiusRatio * chargeRadiusRatio * inverseCouplingJet - unitTaylorJet
    )
    horizonScalarDerivativeJet = jetDiv(
        chargeRadiusRatio * chargeRadiusRatio * scaledCouplingDerivativeJet,
        2 * horizonMetricDerivativeJet,
    )
    horizonScalarSecondDerivativeJet = jetDiv(
        jetMul(
            chargeRadiusRatio * chargeRadiusRatio * couplingSecondDerivativeJet / 2
            - 2 * chargeRadiusRatio * chargeRadiusRatio * inverseCouplingJet
            - chargeRadiusRatio
            * chargeRadiusRatio
            * jetShift(
                jetMul(scaledCouplingDerivativeJet, horizonScalarDerivativeJet)
            ),
            horizonScalarDerivativeJet,
        ),
        2 * horizonMetricDerivativeJet,
    )
    horizonMassDerivativeJet = (
        -0.5 * chargeRadiusRatio * chargeRadiusRatio * inverseCouplingJet
    )
    horizonMassSecondDerivativeJet = -0.5 * jetShift(
        chargeRadiusRatio
        * chargeRadiusRatio
        * jetMul(scaledCouplingDerivativeJet, horizonScalarDerivativeJet)
        + jetMul(
            horizonMetricDerivativeJet,
            jetMul(horizonScalarDerivativeJet, horizonScalarDerivativeJet),
        )
    )
    signedHorizonOffset = -horizonOffset
    initialState = np.array(
        [
            0.5 * unitTaylorJet
            + horizonMassDerivativeJet * signedHorizonOffset
            + 0.5
            * horizonMassSecondDerivativeJet
            * signedHorizonOffset
            * signedHorizonOffset,
            unitTaylorJet
            + horizonScalarDerivativeJet * signedHorizonOffset
            + 0.5
            * horizonScalarSecondDerivativeJet
            * signedHorizonOffset
            * signedHorizonOffset,
            horizonScalarDerivativeJet
            + horizonScalarSecondDerivativeJet * signedHorizonOffset,
            jetShift(jetMul(horizonScalarDerivativeJet, horizonScalarDerivativeJet))
            * signedHorizonOffset
            + 0.5
            * jetShift(
                jetMul(horizonScalarDerivativeJet, horizonScalarDerivativeJet)
                + 2
                * jetMul(
                    horizonScalarDerivativeJet, horizonScalarSecondDerivativeJet
                )
            )
            * signedHorizonOffset
            * signedHorizonOffset,
        ]
    )

    def jetRhs(horizonToRadius, stateVector):
        massJet, scalarJet, scalarDerivativeJet, redshiftJet = stateVector.reshape(
            4, 3
        )
        metricJet = unitTaylorJet - 2 * horizonToRadius * massJet
        # Avoid accumulation of roundoff in the exact RN background.
        metricJet[0] = (1 - horizonToRadius) * (
            1 - chargeRadiusRatio * chargeRadiusRatio * horizonToRadius
        )
        inverseCouplingJet, scaledCouplingDerivativeJet, _ = couplingJets(
            scalarJet, quadraticCoupling, quarticCoupling, sexticCoupling
        )
        massDerivativeJet = -0.5 * (
            chargeRadiusRatio * chargeRadiusRatio * inverseCouplingJet
            + jetShift(
                jetMul(
                    metricJet,
                    jetMul(scalarDerivativeJet, scalarDerivativeJet),
                )
            )
        )
        scalarSecondDerivativeJet = jetDiv(
            -jetMul(
                -2 * massJet
                + horizonToRadius
                * chargeRadiusRatio
                * chargeRadiusRatio
                * inverseCouplingJet,
                scalarDerivativeJet,
            )
            + 0.5
            * chargeRadiusRatio
            * chargeRadiusRatio
            * scaledCouplingDerivativeJet,
            metricJet,
        )
        return np.array(
            [
                massDerivativeJet,
                scalarDerivativeJet,
                scalarSecondDerivativeJet,
                horizonToRadius
                * jetShift(jetMul(scalarDerivativeJet, scalarDerivativeJet)),
            ]
        ).ravel()

    solution = integrateRadial(
        jetRhs,
        (1 / (1 - horizonOffset), math.inf),
        initialState.ravel(),
        method="DOP853",
        rtol=relativeTolerance,
        atol=relativeTolerance * 0.002,
        dense_output=True,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    boundaryJets = solution.y[:, -1].reshape(4, 3)
    zeroModeBoundarySlope = boundaryJets[2, 0]
    horizonGap = 1 - chargeRadiusRatio * chargeRadiusRatio
    rnMassHorizon = (1 + chargeRadiusRatio * chargeRadiusRatio) / 2

    def projectTerms(radius):
        horizonToRadius = 1 / radius
        sampledJets = solution.atRadius(radius).reshape(4, 3)
        zeroMode, zeroModeDerivative = sampledJets[1, 0], sampledJets[2, 0]
        rnMetricFactor = (1 - horizonToRadius) * (
            1 - chargeRadiusRatio * chargeRadiusRatio * horizonToRadius
        )
        return (
            zeroMode**4,
            horizonToRadius * rnMetricFactor * zeroMode * zeroModeDerivative**3,
            zeroMode**6,
        )

    quarticModeIntegral = radialProjection(
        lambda radius: projectTerms(radius)[0],
        epsabs=2e-13,
        epsrel=2e-13,
    )[0]
    gradientModeIntegral = radialProjection(
        lambda radius: projectTerms(radius)[1],
        epsabs=2e-13,
        epsrel=2e-13,
    )[0]
    sexticModeIntegral = radialProjection(
        lambda radius: projectTerms(radius)[2],
        epsabs=2e-13,
        epsrel=2e-13,
    )[0]

    # Independent Green-identity projection for the fifth-order source.
    # This uses u,u3,m2,m4,chi2,chi4 but never the fifth-order scalar u5.
    def projectQuintic(radius):
        horizonToRadius = 1 / radius
        massJet, scalarJet, scalarDerivativeJet, redshiftJet = solution.atRadius(
            radius
        ).reshape(4, 3)
        zeroMode, cubicScalarCorrection = scalarJet[:2]
        zeroModeDerivative, cubicScalarDerivative = scalarDerivativeJet[:2]
        quadraticRedshiftCorrection, quarticRedshiftCorrection = redshiftJet[1:]
        rnMetricFactor = (1 - horizonToRadius) * (
            1 - chargeRadiusRatio * chargeRadiusRatio * horizonToRadius
        )
        quadraticMetricCorrection = -2 * horizonToRadius * massJet[1]
        quarticMetricCorrection = -2 * horizonToRadius * massJet[2]
        quadraticOperatorCorrection = (
            quadraticMetricCorrection - rnMetricFactor * quadraticRedshiftCorrection
        )
        quarticOperatorCorrection = (
            quarticMetricCorrection
            - quadraticMetricCorrection * quadraticRedshiftCorrection
            + rnMetricFactor
            * (
                quadraticRedshiftCorrection * quadraticRedshiftCorrection / 2
                - quarticRedshiftCorrection
            )
        )
        nonlinearSource = (
            (3 * quadraticCoupling * quadraticCoupling - 6 * quarticCoupling)
            * zeroMode
            * zeroMode
            * cubicScalarCorrection
            + (
                -(quadraticCoupling**3) / 2
                + 3 * quadraticCoupling * quarticCoupling
                - 3 * sexticCoupling
            )
            * zeroMode**5
            + quadraticCoupling
            * quadraticRedshiftCorrection
            * cubicScalarCorrection
            - (quadraticCoupling * quadraticCoupling - 2 * quarticCoupling)
            * quadraticRedshiftCorrection
            * zeroMode**3
            - quadraticCoupling
            * (
                quadraticRedshiftCorrection * quadraticRedshiftCorrection / 2
                - quarticRedshiftCorrection
            )
            * zeroMode
        )
        return (
            (
                quadraticOperatorCorrection * cubicScalarDerivative
                + quarticOperatorCorrection * zeroModeDerivative
            )
            * zeroModeDerivative
            + chargeRadiusRatio * chargeRadiusRatio * zeroMode * nonlinearSource
        )

    projectedQuinticCoefficient = (
        radialProjection(projectQuintic, epsabs=2e-13, epsrel=2e-13)[0]
        / zeroModeBoundarySlope
    )
    cubicCouplingSlope = (
        -2
        * chargeRadiusRatio
        * chargeRadiusRatio
        * quarticModeIntegral
        / zeroModeBoundarySlope
    )
    criticalQuartic = (
        quadraticCoupling * quadraticCoupling / 2
        + gradientModeIntegral
        / (chargeRadiusRatio * chargeRadiusRatio * quarticModeIntegral)
    )
    sourceChargeDerivative = (
        -2 * zeroModeBoundarySlope / (chargeRadiusRatio * horizonGap)
    )
    criticalMassRatio = (
        2 * chargeRadiusRatio / (1 + chargeRadiusRatio * chargeRadiusRatio)
    )
    detuningCoefficient = (
        criticalMassRatio
        * sourceChargeDerivative
        * (1 + chargeRadiusRatio * chargeRadiusRatio) ** 2
        / (2 * horizonGap)
    )
    responseSlope = (
        4
        * math.pi
        * zeroModeBoundarySlope
        / (rnMassHorizon * rnMassHorizon * horizonGap)
    )
    return (
        dict(
            QH=chargeRadiusRatio,
            mu=quadraticCoupling,
            a4=quarticCoupling,
            a6=sexticCoupling,
            A=boundaryJets[1, 0],
            g_horizon=boundaryJets[1, 1],
            v_horizon=boundaryJets[1, 2],
            v_projection=projectedQuinticCoefficient,
            p0=zeroModeBoundarySlope,
            M2=boundaryJets[0, 1],
            M4=boundaryJets[0, 2],
            I4=quarticModeIntegral,
            Igradient=gradientModeIntegral,
            I6=sexticModeIntegral,
            g_slope=cubicCouplingSlope,
            a4_star=criticalQuartic,
            alpha=detuningCoefficient,
            kappa=responseSlope,
            v_a6_slope=-3
            * chargeRadiusRatio
            * chargeRadiusRatio
            * sexticModeIntegral
            / zeroModeBoundarySlope,
        ),
        solution,
    )
