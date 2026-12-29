"""Flat RN onset, source fits and the reconstruction coefficient at M = 1."""

import math
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from background.flat import integrateRadial, solveBranch
from critical.flat_hierarchy import solveExteriorJets


@lru_cache(None)
def criticalRn(quadraticCoupling):
    """Locate the first RN scalar zero mode at fixed quadratic coupling mu.

    The first sign change of the source selects the fundamental onset.
    Results include QH, q = Q/M, the logarithmic transmission b.
    The cache only reuses computations within this Python process.
    """

    def rnSource(trialChargeRadiusRatio):
        horizonOffset = 3e-8
        horizonMetricDerivative = (
            trialChargeRadiusRatio * trialChargeRadiusRatio - 1
        )
        horizonModeDerivative = (
            -quadraticCoupling
            * trialChargeRadiusRatio
            * trialChargeRadiusRatio
            / horizonMetricDerivative
        )
        horizonModeSecondDerivative = (
            (
                -quadraticCoupling * trialChargeRadiusRatio * trialChargeRadiusRatio
                - 2 * trialChargeRadiusRatio * trialChargeRadiusRatio
            )
            * horizonModeDerivative
            / (2 * horizonMetricDerivative)
        )

        def rnModeRhs(horizonToRadius, modeState):
            rnMetricFactor = (1 - horizonToRadius) * (
                1
                - trialChargeRadiusRatio * trialChargeRadiusRatio * horizonToRadius
            )
            rnMetricDerivative = (
                -(1 + trialChargeRadiusRatio * trialChargeRadiusRatio)
                + 2
                * trialChargeRadiusRatio
                * trialChargeRadiusRatio
                * horizonToRadius
            )
            return [
                modeState[1],
                -(
                    rnMetricDerivative * modeState[1]
                    + quadraticCoupling
                    * trialChargeRadiusRatio
                    * trialChargeRadiusRatio
                    * modeState[0]
                )
                / rnMetricFactor,
            ]

        modeSolution = integrateRadial(
            rnModeRhs,
            (1 / (1 - horizonOffset), math.inf),
            [
                1
                - horizonModeDerivative * horizonOffset
                + 0.5 * horizonModeSecondDerivative * horizonOffset**2,
                horizonModeDerivative - horizonModeSecondDerivative * horizonOffset,
            ],
            method="DOP853",
            rtol=3e-14,
            atol=2e-16,
        )
        if not modeSolution.success:
            raise RuntimeError(modeSolution.message)
        return modeSolution.y[0, -1]

    ratioGrid = np.linspace(0.05, 0.998, 130)
    previousSource = rnSource(ratioGrid[0])
    for lowerRatio, upperRatio in zip(ratioGrid[:-1], ratioGrid[1:]):
        nextSource = rnSource(upperRatio)
        if previousSource * nextSource < 0:
            chargeRadiusRatio = brentq(
                rnSource, lowerRatio, upperRatio, xtol=5e-15, rtol=9e-16
            )
            return dict(
                QH=chargeRadiusRatio,
                q=2
                * chargeRadiusRatio
                / (1 + chargeRadiusRatio * chargeRadiusRatio),
                b=math.cosh(math.pi * math.sqrt(quadraticCoupling - 0.25))
                / math.pi,
                residual=rnSource(chargeRadiusRatio),
            )
        previousSource = nextSource
    raise RuntimeError("Node-free RN threshold not bracketed")


def fitExterior(
    couplings, minimumAmplitude=0.006, maximumAmplitude=0.03, count=13, degree=4
):
    """Fit the fixed-q critical source map in s = psi_H**2.

    Scaling s by hi**2 conditions the polynomial fit. Coefficients are
    then converted back to physical powers of s. Window variants test
    fitting sensitivity; solveExteriorJets() provides an independent
    variational calculation, without finite-amplitude fitting.
    """
    criticalData = criticalRn(couplings[0])
    amplitudes = np.linspace(minimumAmplitude, maximumAmplitude, count)
    squaredAmplitudes = amplitudes * amplitudes
    amplitudeScale = maximumAmplitude * maximumAmplitude
    rows = [
        solveBranch(float(sampleAmplitude), criticalData["q"], couplings, True)
        for sampleAmplitude in amplitudes
    ]
    sourceCoefficients = np.polynomial.polynomial.polyfit(
        squaredAmplitudes / amplitudeScale,
        [
            record["source"] / sampleAmplitude
            for record, sampleAmplitude in zip(rows, amplitudes)
        ],
        degree,
    ) / amplitudeScale ** np.arange(degree + 1)
    responseCoefficients = np.polynomial.polynomial.polyfit(
        squaredAmplitudes / amplitudeScale,
        [
            record["Pi"] / sampleAmplitude
            for record, sampleAmplitude in zip(rows, amplitudes)
        ],
        degree,
    ) / amplitudeScale ** np.arange(degree + 1)
    # Linear detuning coefficient: extrapolate derivative of source/a to a=0.
    detuningAmplitudes = np.array([0.002, 0.004, 0.006])
    detuningStep = 2e-6
    detuningResponses = [
        (
            solveBranch(
                float(sampleAmplitude),
                criticalData["q"] * (1 + detuningStep),
                couplings,
                True,
            )["source"]
            - solveBranch(
                float(sampleAmplitude),
                criticalData["q"] * (1 - detuningStep),
                couplings,
                True,
            )["source"]
        )
        / (2 * detuningStep * sampleAmplitude)
        for sampleAmplitude in detuningAmplitudes
    ]
    detuningCoefficient = np.polynomial.polynomial.polyfit(
        detuningAmplitudes**2, detuningResponses, 2
    )[0]
    return dict(
        c0=sourceCoefficients[0],
        g=sourceCoefficients[1],
        v=sourceCoefficients[2],
        next=sourceCoefficients[3],
        kappa=responseCoefficients[0],
        alpha=detuningCoefficient,
        window=[minimumAmplitude, maximumAmplitude],
        degree=degree,
    )


def flat_calibration(a2, a6, *, refine_hierarchy=False):
    """Calculate RN onset, zero-mode hierarchy, D and C at fixed M=1.

    The optional refinement changes both variational solves at the same
    RN onset. Only the critical mode and exterior hierarchy enter C.
    """
    critical = criticalRn(a2)
    base, _ = solveExteriorJets(critical['QH'], a2, 0.,
                                useRefinedTolerances=refine_hierarchy)
    tuned, _ = solveExteriorJets(critical['QH'], a2, base['a4_star'], a6,
                                 useRefinedTolerances=refine_hierarchy)
    sigma = tuned['p0']
    mass_h = (1+critical['QH']**2)/2
    D = mass_h*sigma/(1+sigma*sigma)
    return dict(a2=a2,a6=a6,a_star=base['a4_star'],v=tuned['v_horizon'],
                g_slope=base['g_slope'],sigma=sigma,D=D,b=critical['b'],
                C=4*D*tuned['v_horizon']/critical['b']**4,
                critical=critical,hierarchy=tuned,r_c=1/mass_h)
