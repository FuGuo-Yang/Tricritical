"""Zero-source branches, equal horizon area and the flat first-law test."""

import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss, legfit, legder, legval
from scipy.integrate import solve_ivp
from scipy.optimize import root, brentq

from background.flat import horizonSeries, horizonState, invCoupling, solveBranch, solveExterior
from critical.flat import criticalRn


@lru_cache(None)
def solveZeroSource(
    horizonScalar, couplings=(1.0, 0.0, 0.0), useRefinedTolerances=False
):
    """Shoot for psi(infinity) = 0 at a specified horizon amplitude.

    Unlike ``solveBranch``, Q/M is an output. This parameterization remains
    useful through the fold of the zero-source branch.
    """
    relativeTolerance, horizonOffset = (
        (5e-14, 2e-8) if useRefinedTolerances else (3e-13, 5e-8)
    )
    criticalRadiusRatio = criticalRn(couplings[0])["QH"]
    chargeRadiusRatio = brentq(
        lambda trialChargeRadiusRatio: solveExterior(
            horizonScalar,
            trialChargeRadiusRatio,
            couplings,
            relativeTolerance,
            horizonOffset,
        )[1],
        criticalRadiusRatio - 0.025,
        min(0.998, criticalRadiusRatio + 0.025),
        xtol=3e-15,
        rtol=9e-16,
    )
    massHorizon, normalizedScalar, normalizedScalarDerivative, logRedshift = (
        solveExterior(
            horizonScalar,
            chargeRadiusRatio,
            couplings,
            relativeTolerance,
            horizonOffset,
        )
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


def mass_source(e, z, c, offset=2e-8, tol=5e-14):
    """Return (mass excess/e², scalar source/e) relative to RN at fixed r_H=1, Q=z.

    Evolve the mass difference itself. u=r_H/r and P=d(psi/e)/du.
    The state uses log(r/r_H) and removes the linear tail at the endpoint.
    """
    a2,a4,a6=c
    _,_,m2,_,_=horizonSeries(e,z,c)
    _,v,P,_,_=horizonState(e,z,c,-offset)
    s=e*e
    def delta(v):
        t=s*v*v
        return math.expm1(-t*(a2+t*(a4+t*a6)))/s
    dm=(0.5*z*z*delta(1.)*offset+0.5*m2*offset**2/s)
    def derivative(u,y):
        dm,v,P=y
        t=s*v*v
        dy=delta(v)
        Y=1+s*dy
        N=(1-u)*(1-z*z*u)-2*u*s*dm
        nu=-(1+z*z)+2*z*z*u+s*(-2*dm+u*z*z*dy)
        return np.array([-.5*(z*z*dy+N*P*P), P,
                         (-nu*P-z*z*v*Y*(a2+2*a4*t+3*a6*t*t))/N])
    def rhs(x,y):
        u=math.exp(-x)
        return -u*derivative(u,y)
    sol=solve_ivp(rhs,(-math.log1p(-offset),math.log(1e12)),[dm,v,P],
                  method='DOP853',rtol=tol,atol=tol*.002)
    if not sol.success:
        raise RuntimeError(sol.message)
    end=sol.y[:,-1]
    return (end-derivative(0.,end)*1e-12)[:2]


def equal_area(cal, d, *, useRefinedTolerances=True):
    """Find the finite-hair zero-source state with the RN area, at fixed M and Q.

    The leading tricritical amplitudes seed the root only. The charge z is
    expressed in horizon units. The physical charge is 2z/(1+z²) at M=1.
    The alternative settings vary both the mass-difference integration and
    the independent zero-source shooting check on the large-amplitude state.
    """
    tol, offset = (5e-14, 2e-8) if useRefinedTolerances else (3e-13, 5e-8)
    a=cal['a_star']+d
    c=(cal['a2'],a,cal['a6'])
    g=cal['g_slope']*d
    e0=math.sqrt(-3*g/(4*cal['v']))
    qc=cal['critical']['q']
    dq=qc*3*g*g/(16*cal['v']*cal['hierarchy']['alpha'])
    def unpack(t):
        q=qc+t[1]*dq
        return t[0]*e0,q,q/(1+math.sqrt(1-q*q))
    def equations(t):
        e,q,z=unpack(t)
        return mass_source(e, z, c, offset=offset, tol=tol)/(d*d)
    def jac(t):
        steps=np.diag([1e-4,2e-3])
        return np.column_stack([(equations(t+h)-equations(t-h))/(2*np.linalg.norm(h))
                                for h in steps])
    result=root(equations,[1.,1.],jac=jac,tol=1e-7)
    et,q,z=unpack(result.x)
    if np.linalg.norm(result.fun)>1e-5 or not .8 < result.x[0] < 1.2:
        raise RuntimeError(str(result))
    state=solveZeroSource(et,c,useRefinedTolerances)
    if abs(state['q']-q)>1e-12:
        raise RuntimeError('Charge mismatch after the independent exterior solve')
    state.update(area_root_charge=q,scaled_residual=result.fun.tolist())
    return state


def entropy_check(et,q,c,n=16):
    """Check equal entropy by integrating psi_0 dPi on n Gauss nodes at fixed M,Q.

    Differentiate the Legendre interpolant of Pi on the same nodes. The affine
    scale cancels in dPi. The exact zero-source endpoint term vanishes.
    """
    nodes,weights=leggauss(n)
    rows=[solveBranch(float(et*(1+t)/2),q,c,True) for t in nodes]
    dPi=legval(nodes,legder(legfit(nodes,[a['Pi'] for a in rows],n-1)))
    return -float(np.dot(weights*dPi,[a['source'] for a in rows]))
