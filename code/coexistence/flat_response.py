"""Source derivatives, response curvature and alternative entropy quadratures."""
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

from background.flat import solveBranch


def centerDeriv(sampleFunction, samplePoint, stepSize):
    """Fourth-order centered derivative using four function evaluations."""
    return (
        sampleFunction(samplePoint - 2 * stepSize)
        - 8 * sampleFunction(samplePoint - stepSize)
        + 8 * sampleFunction(samplePoint + stepSize)
        - sampleFunction(samplePoint + 2 * stepSize)
    ) / (12 * stepSize)


def entropyCurv(
    horizonScalar,
    chargeMassRatio,
    couplings,
    derivativeStep=None,
    useRefinedTolerances=False,
):
    """Evaluate response-coordinate curvature d psi_0/d Pi at fixed ADM Q/M.

    At zero source, the manuscript's normalized amplitude curvature is
    K = (d Pi/d eps)**2 / kappa times this returned diagnostic, where
    kappa is the critical response slope. The positive conversion factor
    preserves the signs and zeros used in the branch and fold checks.
    """
    if derivativeStep is None:
        derivativeStep = max(horizonScalar * 0.02, 2e-5)
    sourceDerivative = centerDeriv(
        lambda trialAmplitude: solveBranch(
            trialAmplitude, chargeMassRatio, couplings, useRefinedTolerances
        )["source"],
        horizonScalar,
        derivativeStep,
    )
    responseDerivative = centerDeriv(
        lambda trialAmplitude: solveBranch(
            trialAmplitude, chargeMassRatio, couplings, useRefinedTolerances
        )["Pi"],
        horizonScalar,
        derivativeStep,
    )
    return sourceDerivative / responseDerivative


@lru_cache(None)
def entropyIntegral(
    horizonScalar,
    chargeMassRatio,
    couplings,
    nodes=16,
    useRefinedTolerances=False,
    returnDetails=False,
    derivativeScale=1.0,
):
    """Compute [Pi*psi_0]-integral(psi_0 dPi) at fixed (M,Q).

    The endpoint is shot by the same fixed-q solver and with the same
    settings as every quadrature node. Keep its finite source residual,
    even when an independently shot solution was intended to have zero
    source. The returned diagnostics separate the endpoint from the
    line integral; neither is a certified numerical error bound.
    """
    quadratureNodes, quadratureWeights = leggauss(nodes)
    sampleAmplitudes = (quadratureNodes + 1) * horizonScalar / 2
    integrandValues = []
    for sampleAmplitude in sampleAmplitudes:
        source = solveBranch(
            float(sampleAmplitude), chargeMassRatio, couplings, useRefinedTolerances
        )["source"]
        derivativeStep = derivativeScale * max(horizonScalar * 0.004, 2e-5)
        responseDerivative = centerDeriv(
            lambda trialAmplitude: solveBranch(
                float(trialAmplitude),
                chargeMassRatio,
                couplings,
                useRefinedTolerances,
            )["Pi"],
            float(sampleAmplitude),
            derivativeStep,
        )
        integrandValues.append(source * responseDerivative)
    lineIntegral = (
        -horizonScalar / 2 * float(np.dot(quadratureWeights, integrandValues))
    )
    endpoint = solveBranch(
        horizonScalar, chargeMassRatio, couplings, useRefinedTolerances
    )
    boundaryTerm = float(endpoint["Pi"] * endpoint["source"])
    entropy = lineIntegral + boundaryTerm
    if returnDetails:
        return dict(
            entropy=entropy,
            line_integral=lineIntegral,
            endpoint_term=boundaryTerm,
            endpoint_source=float(endpoint["source"]),
            endpoint_Pi=float(endpoint["Pi"]),
            endpoint_q_residual=float(endpoint["q"] - chargeMassRatio),
            nodes=nodes,
            refined_exterior=useRefinedTolerances,
        )
    return entropy


def deriv7Point(sampleFunction, samplePoint, stepSize):
    """Sixth-order centered derivative with a symmetric seven-point stencil."""
    return (
        -sampleFunction(samplePoint - 3 * stepSize)
        + 9 * sampleFunction(samplePoint - 2 * stepSize)
        - 45 * sampleFunction(samplePoint - stepSize)
        + 45 * sampleFunction(samplePoint + stepSize)
        - 9 * sampleFunction(samplePoint + 2 * stepSize)
        + sampleFunction(samplePoint + 3 * stepSize)
    ) / (60 * stepSize)


def entropyCurv7(horizonScalar, chargeMassRatio, couplings, relativeStep=0.15):
    """Evaluate fixed-q d psi_0/d Pi with seven-point derivatives.

    This is the response-coordinate diagnostic returned by entropyCurv,
    rather than the normalized amplitude curvature K in the manuscript.
    """
    derivativeStep = relativeStep * horizonScalar
    return deriv7Point(
        lambda trialAmplitude: solveBranch(
            float(trialAmplitude), chargeMassRatio, couplings, True
        )["source"],
        horizonScalar,
        derivativeStep,
    ) / deriv7Point(
        lambda trialAmplitude: solveBranch(
            float(trialAmplitude), chargeMassRatio, couplings, True
        )["Pi"],
        horizonScalar,
        derivativeStep,
    )
