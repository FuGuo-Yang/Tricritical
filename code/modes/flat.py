"""Constrained radial perturbations and positive growth-rate shooting."""

import math
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from critical.flat import criticalRn
from background.flat import horizonState, invCoupling, tailTerms, integrateRadial

class RadialPerturbationProblem:
    """A full exterior background and its constrained spherical Jacobi field.

    All internal integrations use r_H = 1 and chi_H = 0. Growth rates
    are converted to asymptotic ADM units only in growthMode().
    """

    def __init__(
        self,
        horizonScalar,
        chargeRadiusRatio,
        couplings,
        useRefinedTolerances=False,
        *,
        integrationTolerance=None,
        horizonStart=None,
    ):
        """Integrate mass, scalar, redshift, Jacobi field and scaled radial gradients."""
        self.horizonScalar = horizonScalar
        self.chargeRadiusRatio = chargeRadiusRatio
        self.couplings = couplings
        self.useRefinedTolerances = useRefinedTolerances
        horizonOffset = (
            (2e-8 if useRefinedTolerances else 5e-8)
            if horizonStart is None
            else horizonStart
        )
        self.horizonOffset = horizonOffset
        relativeTolerance = (
            (5e-14 if useRefinedTolerances else 3e-13)
            if integrationTolerance is None
            else integrationTolerance
        )
        self.relativeTolerance = relativeTolerance
        if horizonScalar == 0:
            quadraticCoupling = couplings[0]
            horizonMetricDerivative = chargeRadiusRatio * chargeRadiusRatio - 1
            horizonModeDerivative = (
                quadraticCoupling
                * chargeRadiusRatio
                * chargeRadiusRatio
                / (1 - chargeRadiusRatio * chargeRadiusRatio)
            )
            horizonModeSecondDerivative = (
                (
                    -quadraticCoupling * chargeRadiusRatio * chargeRadiusRatio
                    - 2 * chargeRadiusRatio * chargeRadiusRatio
                )
                * horizonModeDerivative
                / (2 * horizonMetricDerivative)
            )
            initialState = [
                (1 + chargeRadiusRatio * chargeRadiusRatio * horizonOffset) / 2,
                0.0,
                0.0,
                0.0,
                1
                - horizonModeDerivative * horizonOffset
                + 0.5 * horizonModeSecondDerivative * horizonOffset * horizonOffset,
                horizonModeDerivative - horizonModeSecondDerivative * horizonOffset,
            ]
        else:
            (
                massHorizon,
                normalizedScalar,
                normalizedScalarDerivative,
                logRedshift,
                _,
            ) = horizonState(
                horizonScalar, chargeRadiusRatio, couplings, -horizonOffset
            )
            inverseCoupling, couplingDerivative, couplingSecondDerivative = (
                invCoupling(horizonScalar, couplings)
            )
            quadraticCoupling, quarticCoupling, sexticCoupling = couplings[:3]
            logCouplingDerivative = (
                2 * quadraticCoupling * horizonScalar
                + 4 * quarticCoupling * horizonScalar**3
                + 6 * sexticCoupling * horizonScalar**5
            )
            logCouplingSecondDerivative = (
                2 * quadraticCoupling
                + 12 * quarticCoupling * horizonScalar**2
                + 30 * sexticCoupling * horizonScalar**4
            )
            logCouplingThirdDerivative = (
                24 * quarticCoupling * horizonScalar
                + 120 * sexticCoupling * horizonScalar**3
            )
            if len(couplings) == 4 and couplings[3]:
                shapeTerms = tailTerms(horizonScalar)
                logCouplingDerivative += couplings[3] * shapeTerms[1]
                logCouplingSecondDerivative += couplings[3] * shapeTerms[2]
                logCouplingThirdDerivative += couplings[3] * shapeTerms[3]
            couplingThirdDerivative = (
                -(logCouplingDerivative**3)
                + 3 * logCouplingDerivative * logCouplingSecondDerivative
                - logCouplingThirdDerivative
            ) * inverseCoupling
            horizonMetricDerivative = (
                chargeRadiusRatio * chargeRadiusRatio * inverseCoupling - 1
            )
            horizonModeDerivative = (
                chargeRadiusRatio
                * chargeRadiusRatio
                * couplingDerivative
                / (2 * horizonMetricDerivative)
            )
            horizonJacobiDerivative = (
                chargeRadiusRatio
                * chargeRadiusRatio
                * couplingSecondDerivative
                / (2 * horizonMetricDerivative)
                - 2 * horizonModeDerivative * horizonModeDerivative
            )
            horizonSecondOrderCoefficient = (
                chargeRadiusRatio * chargeRadiusRatio * couplingSecondDerivative / 2
                - 2 * chargeRadiusRatio * chargeRadiusRatio * inverseCoupling
                - chargeRadiusRatio
                * chargeRadiusRatio
                * couplingDerivative
                * horizonModeDerivative
            )
            horizonCoefficientDerivative = (
                chargeRadiusRatio * chargeRadiusRatio * couplingThirdDerivative / 2
                - 2 * chargeRadiusRatio * chargeRadiusRatio * couplingDerivative
                - chargeRadiusRatio
                * chargeRadiusRatio
                * (
                    couplingSecondDerivative * horizonModeDerivative
                    + couplingDerivative * horizonJacobiDerivative
                )
            )
            horizonJacobiSecondDerivative = (
                horizonCoefficientDerivative * horizonModeDerivative
                + horizonSecondOrderCoefficient * horizonJacobiDerivative
            ) / (
                2 * horizonMetricDerivative
            ) - horizonSecondOrderCoefficient * horizonModeDerivative * chargeRadiusRatio * chargeRadiusRatio * couplingDerivative / (
                2 * horizonMetricDerivative * horizonMetricDerivative
            )
            initialState = [
                massHorizon,
                horizonScalar * normalizedScalar,
                horizonScalar * normalizedScalarDerivative,
                logRedshift,
                1
                - horizonJacobiDerivative * horizonOffset
                + 0.5
                * horizonJacobiSecondDerivative
                * horizonOffset
                * horizonOffset,
                horizonJacobiDerivative
                - horizonJacobiSecondDerivative * horizonOffset,
            ]

        def jacobiRhs(horizonToRadius, stateVector):
            (
                massHorizon,
                scalarField,
                scalarDerivative,
                logRedshift,
                jacobiField,
                jacobiDerivative,
            ) = stateVector
            metricFactor = 1 - 2 * massHorizon * horizonToRadius
            inverseCoupling, couplingDerivative, couplingSecondDerivative = (
                invCoupling(scalarField, couplings)
            )
            if horizonScalar == 0:
                metricFactor = (1 - horizonToRadius) * (
                    1 - chargeRadiusRatio * chargeRadiusRatio * horizonToRadius
                )
            firstDerivativeCoefficient = (
                -2 * massHorizon
                + horizonToRadius
                * chargeRadiusRatio
                * chargeRadiusRatio
                * inverseCoupling
            ) / metricFactor
            scalarSecondDerivative = (
                -firstDerivativeCoefficient * scalarDerivative
                + chargeRadiusRatio
                * chargeRadiusRatio
                * couplingDerivative
                / (2 * metricFactor)
            )
            jacobiPotential = (
                chargeRadiusRatio
                * chargeRadiusRatio
                * couplingSecondDerivative
                / (2 * metricFactor)
                - 2
                * (
                    (1 + horizonToRadius * firstDerivativeCoefficient)
                    * scalarDerivative
                    * scalarDerivative
                    + 2
                    * horizonToRadius
                    * scalarDerivative
                    * scalarSecondDerivative
                )
            )
            return [
                -0.5
                * (
                    chargeRadiusRatio * chargeRadiusRatio * inverseCoupling
                    + metricFactor * scalarDerivative * scalarDerivative
                ),
                scalarDerivative,
                scalarSecondDerivative,
                horizonToRadius * scalarDerivative * scalarDerivative,
                jacobiDerivative,
                -firstDerivativeCoefficient * jacobiDerivative
                + jacobiPotential * jacobiField,
            ]

        solution = integrateRadial(
            jacobiRhs,
            (1 / (1 - horizonOffset), math.inf),
            initialState,
            rtol=relativeTolerance,
            atol=relativeTolerance * 0.002,
            method="DOP853",
            dense_output=True,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        self.backgroundSolution = solution
        (
            self.massHorizon,
            self.boundarySource,
            _,
            self.boundaryLogRedshift,
            self.jacobiBoundaryValue,
            self.jacobiBoundarySlope,
        ) = solution.y[:, -1]
        grid = np.unique(
            np.r_[
                np.geomspace(1 / (1 - horizonOffset), 100, 4001),
                np.geomspace(100, 1e16, 1200),
            ]
        )
        jacobiValues = solution.atRadius(grid)[4]
        jacobiNodes = []
        for gridIndex in np.flatnonzero(jacobiValues[:-1] * jacobiValues[1:] < 0):
            jacobiNodes.append(
                brentq(
                    lambda radius: solution.atRadius(radius)[4],
                    grid[gridIndex],
                    grid[gridIndex + 1],
                    xtol=2e-15,
                )
            )
        self.jacobiNodes = jacobiNodes
        self.nodeSearchGrid = grid

    def radialTerms(self, logHorizonDistance):
        """Return (V, dr_star/dx) in x = ln(r - 1), in horizon time units."""
        radius = 1 + math.exp(logHorizonDistance)
        horizonToRadius = 1 / radius
        background = self.backgroundSolution
        # The scalar dense-output path avoids vector sorting for every RHS call.
        fields = (background._solution.sol(np.log(radius))
                  if radius <= background.outerRadius else background.atRadius(radius))
        massHorizon, scalarField, scalarDerivative, logRedshift, _, _ = fields
        metricFactor = 1 - 2 * massHorizon * horizonToRadius
        if self.horizonScalar == 0:
            metricFactor = (1 - horizonToRadius) * (
                1
                - self.chargeRadiusRatio * self.chargeRadiusRatio * horizonToRadius
            )
        inverseCoupling, couplingDerivative, couplingSecondDerivative = invCoupling(
            scalarField, self.couplings
        )
        redshiftFactor = math.exp(-logRedshift)
        potentialBracket = (
            1
            - metricFactor
            - 2
            * horizonToRadius
            * horizonToRadius
            * scalarDerivative
            * scalarDerivative
            + self.chargeRadiusRatio
            * self.chargeRadiusRatio
            * horizonToRadius
            * horizonToRadius
            * (
                couplingSecondDerivative / 2
                - inverseCoupling
                + 2
                * horizonToRadius
                * horizonToRadius
                * inverseCoupling
                * scalarDerivative
                * scalarDerivative
                - 2 * horizonToRadius * couplingDerivative * scalarDerivative
            )
        )
        radialPotential = (
            metricFactor
            * horizonToRadius
            * horizonToRadius
            * redshiftFactor
            * redshiftFactor
            * potentialBracket
        )
        tortoiseDx = (radius - 1) / (metricFactor * redshiftFactor)
        return radialPotential, tortoiseDx

    def modeMismatch(self, growthRate, outerFactor=24.0, relativeTolerance=2e-10,
                     matchingRadius=1.7):
        # Horizon-normalized time. D=(dZ/dr*)/Z; Riccati flows from both ends.
        """Match the two decaying Riccati solutions for trial positive Omega.

        The mismatch vanishes at a negative eigenvalue omega**2 = -Omega**2.
        A Frobenius correction at the finite horizon start is essential for
        very soft modes; the far boundary is placed at outerFactor/Omega.
        """
        relativeTolerance = max(4e-14, min(relativeTolerance, growthRate * 1e-4))
        innerCoordinate = math.log(self.horizonOffset / (1 - self.horizonOffset))
        outerCoordinate = math.log(max(100.0, outerFactor / growthRate) - 1)
        matchingCoordinate = math.log(matchingRadius - 1.0)
        if not innerCoordinate < matchingCoordinate < outerCoordinate:
            raise ValueError("Matching radius must lie between shooting endpoints.")

        def riccatiRhs(logHorizonDistance, riccatiState):
            radialPotential, tortoiseDerivative = self.radialTerms(
                logHorizonDistance
            )
            return [
                tortoiseDerivative
                * (
                    radialPotential
                    + growthRate * growthRate
                    - riccatiState[0] * riccatiState[0]
                )
            ]

        horizonGap = (
            1
            - self.chargeRadiusRatio
            * self.chargeRadiusRatio
            * invCoupling(self.horizonScalar, self.couplings)[0]
        )
        innerPotential, _ = self.radialTerms(innerCoordinate)
        # First Frobenius correction is essential for modes much softer
        # than the finite horizon cutoff. D=Omega+V/(lambda+2 Omega)+O(off^2).
        innerSolution = solve_ivp(
            riccatiRhs,
            (innerCoordinate, matchingCoordinate),
            [growthRate + innerPotential / (horizonGap + 2 * growthRate)],
            method="DOP853",
            rtol=relativeTolerance,
            atol=relativeTolerance * 1e-4,
        )
        outerSolution = solve_ivp(
            riccatiRhs,
            (outerCoordinate, matchingCoordinate),
            [-growthRate],
            method="DOP853",
            rtol=relativeTolerance,
            atol=relativeTolerance * 1e-3,
        )
        if not innerSolution.success or not outerSolution.success:
            raise RuntimeError("Riccati pole before matching point")
        return innerSolution.y[0, -1] - outerSolution.y[0, -1]

    def growthMode(self, outerFactor=24.0, relativeTolerance=2e-10,
                   matchingRadius=1.7):
        """Find the single unstable ground mode by a genuine spectral root.

        The RN threshold estimate supplies a search bracket only. The root
        always comes from the full-background Riccati mismatch.
        """
        if len(self.jacobiNodes) != 1:
            raise ValueError(
                "Ground growing mode requires exactly one zero-energy node"
            )
        criticalData = criticalRn(self.couplings[0])
        # Near-threshold estimate provides a bracket, not an imposed eigenvalue.
        rnProblem = RadialPerturbationProblem(
            0.0, criticalData["QH"], self.couplings
        )
        zeroModeBoundarySlope = rnProblem.jacobiBoundarySlope
        estimatedGrowthRate = max(
            1e-10,
            -zeroModeBoundarySlope
            * self.jacobiBoundaryValue
            / (1 + zeroModeBoundarySlope * zeroModeBoundarySlope),
        )
        @lru_cache(None)
        def mismatch(trialGrowthRate):
            return self.modeMismatch(trialGrowthRate, outerFactor, relativeTolerance,
                                     matchingRadius)

        trialResults = []
        bracket = None
        for factor in [0.1, 0.3, 0.6, 1.0, 1.5, 2.5, 5.0, 10.0]:
            trialGrowthRate = estimatedGrowthRate * factor
            try:
                mismatchValue = mismatch(trialGrowthRate)
            except RuntimeError:
                continue
            trialResults.append((trialGrowthRate, mismatchValue))
            if len(trialResults) >= 2 and trialResults[-2][1] * mismatchValue <= 0:
                bracket = (trialResults[-2][0], trialGrowthRate)
                break
        if bracket is None:
            raise RuntimeError("No growing-mode bracket: " + str(trialResults))
        growthRate = brentq(
            mismatch,
            *bracket,
            xtol=min(2e-13, estimatedGrowthRate * 1e-6),
            rtol=2e-10,
        )
        return dict(
            omega_horizon=growthRate,
            omega_M=self.massHorizon
            * math.exp(self.boundaryLogRedshift)
            * growthRate,
            threshold_estimate_horizon=estimatedGrowthRate,
            residual=mismatch(growthRate),
            outer_factor=outerFactor,
            matching_radius=matchingRadius,
        )

    def backgroundInfo(self):
        """Summarize the background, node count and sampled potential minimum.

        A negative sampled potential alone is not a proof of instability.
        """
        potential = [
            self.radialTerms(float(logHorizonDistance))[0]
            for logHorizonDistance in np.linspace(-12, 8, 1200)
        ]
        return dict(
            psi_H=self.horizonScalar,
            QH=self.chargeRadiusRatio,
            model=self.couplings,
            q=self.chargeRadiusRatio / self.massHorizon,
            source=self.boundarySource,
            chi_inf=self.boundaryLogRedshift,
            w0=self.jacobiBoundaryValue,
            wprime0=self.jacobiBoundarySlope,
            zero_energy_nodes=self.jacobiNodes,
            node_count=len(self.jacobiNodes),
            min_sampled_wprime=float(
                self.backgroundSolution.atRadius(self.nodeSearchGrid)[5].min()
            ),
            min_potential=min(potential),
        )
