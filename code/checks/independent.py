"""Independent analytic-limit and projection checks, with fresh ODE integrations.

Run with python code/run.py --check from the repository root.
No numerical data file is read. Published rounded values appear only as test
references, never as inputs to a solver or calibration.
"""
import math
import time
import numpy as np
from background import flat as fb
from critical.flat import criticalRn
from critical import flat_hierarchy as fh
from background import ads as ab
from critical.ads import tricritical
from critical import ads_hierarchy as ah


def run_checks():
    """Return checks of coupling derivatives, RN limits, and fifth-order coefficients."""
    started=time.monotonic(); results={}
    # Compare derivatives with an independently differentiated exponential.
    p=.137; mu,a4,a6=1.5,2.1,.5
    y,yp,ypp=ab.coupling(p,mu,a4,a6)
    f=lambda x:math.exp(-mu*x*x-a4*x**4-a6*x**6)
    d=2e-5
    yp_fd=(f(p-2*d)-8*f(p-d)+8*f(p+d)-f(p+2*d))/(12*d)
    ypp_fd=(-f(p+2*d)+16*f(p+d)-30*f(p)+16*f(p-d)-f(p-2*d))/(12*d*d)
    assert abs(yp-yp_fd)<2e-10
    assert abs(ypp-ypp_fd)<2e-6
    assert np.allclose(fb.invCoupling(p,(mu,a4,a6)),(y,yp,ypp),rtol=2e-14)
    results['coupling_derivatives']={'first_abs_error':abs(yp-yp_fd),'second_abs_error':abs(ypp-ypp_fd)}
    # Taylor division must recover independent input coefficients.
    a=np.array([.9,-.7,.3]);b=np.array([1.4,.6,-.2])
    assert np.allclose(fh.jetMul(fh.jetDiv(a,b),b),a,rtol=0,atol=2e-16)
    assert np.allclose(ah.mul(ah.div(a,b),b),a,rtol=0,atol=2e-16)
    # Analytic RN metric and temperature in the AdS L=1 convention.
    h=.3;Q=.25
    rn=ab.exterior(0.,h,Q,(1.,0.,0.),tol=2e-13,offset=2e-7)
    expected_M=h*(1+h*h)/2+Q*Q/(2*h)
    expected_T=(1+3*h*h-Q*Q/h**2)/(4*math.pi*h)
    assert abs(rn['M']-expected_M)<1e-14
    assert abs(rn['T']-expected_T)<1e-14
    assert rn['J']==rn['response']==rn['chi_inf']==0
    results['RN_AdS_limit']={'mass':rn['M'],'temperature':rn['T']}
    # The flat onset is freshly shot, then the cubic coefficient is projected.
    onset=criticalRn(1.)
    base,_=fh.solveExteriorJets(onset['QH'],1.,0.)
    tuned,_=fh.solveExteriorJets(onset['QH'],1.,base['a4_star'])
    assert abs(onset['residual'])<1e-10
    assert abs(base['a4_star']-1.450442353)<2e-8
    assert abs(tuned['g_horizon'])<2e-10
    assert abs(tuned['v_horizon']-tuned['v_projection'])<2e-9
    assert abs(tuned['v_horizon']-.592490)<2e-6
    results['flat_hierarchy']={k:float(tuned[k]) for k in ('a4_star','g_horizon','v_horizon','v_projection','alpha','kappa')}
    results['flat_hierarchy']['onset_source_residual']=onset['residual']
    # Independent AdS hierarchy versus the finite-amplitude source-fit calibration.
    hierarchical=ah.evaluate(1.,.3,tol=2e-13,offset=2e-7)
    fitted=tricritical(mu=1.,a6=0.,h=.3,tol=5e-14,span=.04,offset=2e-8)
    assert abs(hierarchical['zero_source_residual'])<1e-9
    assert abs(hierarchical['g_residual'])<1e-9
    assert abs(hierarchical['a_star']-fitted['a_star'])<2e-8
    fit_v=fitted.get('v_star',fitted.get('v'))
    assert fit_v is not None, fitted.keys()
    assert abs(hierarchical['v_a6_0']/fit_v-1)<3e-6
    assert abs(hierarchical['v_a6_slope']/hierarchical['v_a6_slope_green']-1)<2e-8
    results['AdS_independent_calibrations']={
        'a_star_hierarchy':hierarchical['a_star'],'a_star_fit':fitted['a_star'],
        'v_hierarchy':hierarchical['v_a6_0'],'v_fit':fit_v,
        'v_relative_difference':abs(hierarchical['v_a6_0']/fit_v-1),
        'sextic_slope_projection_relative_difference':abs(hierarchical['v_a6_slope']/hierarchical['v_a6_slope_green']-1)}
    results['elapsed_seconds']=time.monotonic()-started
    return results
