"""Fresh numerical study: coefficients -> coexistence -> modes -> interiors.

All modules communicate through returned Python objects. The numerical solvers
never read files. The driver writes its final report only after all calculations.
"""
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.optimize import brentq

from critical.flat import flat_calibration
from settings import ADS_DISTANCES, FAMILIES, FLAT_DISTANCES, QUICK_DISTANCES


def flat_point(cal, distance, quick=False):
    """Independently solve one flat equal-entropy saddle, its rate and interior.

    Return the full root residual, exterior mode, terminal-gradient diagnostics,
    static reconstruction, and angular reconstruction discrepancy.
    """
    from background.flat import solveBranch
    from coexistence.flat import equal_area, entropy_check
    from modes.flat import RadialPerturbationProblem
    from interior.flat import solveInterior
    c=(cal['a2'],cal['a_star']+distance,cal['a6'])
    selected=equal_area(cal,distance)
    et=selected['psi_H']
    q=selected['area_root_charge']
    eu=brentq(lambda e:solveBranch(e,q,c,True)['source'],.35*et,.8*et,
              xtol=2e-11,rtol=2e-10)
    exterior=solveBranch(eu,q,c,True)
    problem=RadialPerturbationProblem(eu,exterior['QH'],c,True)
    mode=problem.growthMode(outerFactor=32.,relativeTolerance=4e-11)
    interior=solveInterior(exterior,c,True)
    beta=interior['beta'];rate=mode['omega_M'];p=2/(3+beta*beta)
    pdyn=2/(3+math.sqrt(cal['C']/rate))
    beta_static=cal['sigma']*cal['r_c']/(cal['b']*exterior['Qpsi'])
    return dict(d=distance,epsilon_u=eu,epsilon_eq=et,Q=q,Omega=rate,
                beta=beta,p=p,p_dynamic=pdyn,p_error_percent=100*(pdyn/p-1),
                beta_static=beta_static,static_beta_error_percent=100*(beta_static/beta-1),
                product_over_C=rate*beta**4/cal['C'],
                equal_state=selected,entropy_residual=entropy_check(et,q,c,8 if quick else 16),
                entropy_root_method='equal area',entropy_check_nodes=8 if quick else 16,
                entropy_area_residual=selected['S']-solveBranch(0.,q,c)['S'],
                exterior=exterior,mode=mode,interior=interior)


def flat_family(a2, a6, distances, quick=False):
    """Compute one flat coupling family and all requested coexistence samples."""
    start=time.monotonic()
    print(f'Calibrating flat ({a2:g},{a6:g})',flush=True)
    cal=flat_calibration(a2,a6);rows=[]
    for d in distances:
        print(f'Solving flat ({a2:g},{a6:g}) d={d:g}',flush=True)
        row=flat_point(cal,d,quick);rows.append(row)
        print(f'flat ({a2:g},{a6:g}) d={d:g}: Omega={row["Omega"]:.6g}, beta={row["beta"]:.6g}',flush=True)
    return dict(boundary='flat',calibration=cal,rows=rows,seconds=time.monotonic()-start)


def ads_family(a2, a6, distances):
    """Compute one AdS family, including an independent zero-mode hierarchy check."""
    from critical import ads as cal_ads
    from coexistence.ads import coexistence
    from modes.ads import growth
    from interior.ads import interior
    from critical.ads_hierarchy import evaluate
    start=time.monotonic()
    print(f'Calibrating AdS ({a2:g},{a6:g})',flush=True)
    cr=cal_ads.tricritical(mu=a2,a6=a6,h=.3,span=.04,tol=5e-14,offset=2e-8)
    tr=cal_ads.transmission(cr,tol=5e-14,offset=2e-8)
    hierarchy=evaluate(a2,.3,tol=2e-13,offset=2e-7)
    cal=dict(a2=a2,a6=a6,a_star=cr['a_star'],v=cr['v'],D=tr['dynamical_coefficient'],
             b=tr['b'],C=tr['C_predicted'],A=tr['A_boundary'],critical=cr,
             transmission=tr,hierarchy=hierarchy)
    rows=[]
    for d in distances:
        print(f'Solving AdS ({a2:g},{a6:g}) d={d:g}',flush=True)
        coexist=coexistence(cr,d,tol=5e-14,offset=2e-8)
        inside=interior(coexist['u'],tol=5e-13,offset=5e-8)
        mode=growth(coexist['u'],tol=3e-13)
        rate=mode['Omega'];beta=inside['beta'];p=2/(3+beta*beta)
        pdyn=2/(3+math.sqrt(cal['C']/rate))
        beta_static=cal['A']/(cal['b']*coexist['u']['response'])
        rows.append(dict(d=d,epsilon_u=coexist['u']['e'],epsilon_eq=coexist['t']['e'],
                         Omega=rate,beta=beta,p=p,p_dynamic=pdyn,p_error_percent=100*(pdyn/p-1),
                         beta_static=beta_static,static_beta_error_percent=100*(beta_static/beta-1),
                         product_over_C=rate*beta**4/cal['C'],coexistence=coexist,mode=mode,interior=inside))
        print(f'AdS ({a2:g},{a6:g}) d={d:g}: Omega={rate:.6g}, beta={beta:.6g}',flush=True)
    return dict(boundary='AdS',calibration=cal,rows=rows,seconds=time.monotonic()-start)


def flat_entropy(cal, points=49):
    """Recompute the flat fixed-M,Q entropy curve at a4-a*=0.002."""
    from background import flat as bg
    from critical.flat import fitExterior
    d=.002;c=(1.,cal['a_star']+d,0.)
    cf=fitExterior(c)
    from coexistence.flat import equal_area
    eq=equal_area(cal,d)
    et=eq['psi_H']
    q=eq['area_root_charge']
    rn=bg.solveBranch(0.,q,c)
    rows=[]
    for e in np.linspace(0.,1.25*et,points):
        b=bg.solveBranch(float(e),q,c,True)
        X=e*e*cf['v']/abs(cf['g'])
        Y=(b['source']*b['Pi']-(b['S']-rn['S']))*cf['v']**2/(cf['kappa']*abs(cf['g'])**3)
        rows.append(dict(X=float(X),Y=float(Y),epsilon=float(e),source=b['source']))
    return dict(boundary='flat',d=d,coefficients=cf,samples=rows)


def ads_entropy(cal, points=81):
    """Recompute the AdS fixed-M,Q potential, with a first-law quadrature check."""
    from critical import ads as cal_ads
    from coexistence.ads import coexistence
    from background.ads import exterior
    from coexistence.ads import potential_sample, first_law_check
    cr=cal['critical'];d=.002
    coex=coexistence(cr,d,tol=5e-14,offset=2e-8)
    charge=coex['t']['Q'];rn_h=coex['rn_h'];c=(1.,cr['a_star']+d,0.)
    linear=exterior(0.,cr['h'],cr['Qc'],(1.,0.,0.),tol=5e-14,offset=2e-8,dense=True)
    k=-linear['sol'].y[2,-1]/linear['T']
    cf=cal_ads.coefficients(cr,c[1],0.,span=.035,tol=5e-14,offset=2e-8)
    g,v=cf['g'],cf['v'];scale=k*abs(g)**3/v**2
    rows=[]
    for e in np.linspace(0.,math.sqrt(abs(g)/v),points):
        row=potential_sample(float(e),charge,c,rn_h,5e-14,2e-8)
        row.update(X=float(e*e*v/abs(g)),Y=row['potential']/scale);rows.append(row)
    integral=first_law_check(coex['u']['e'],charge,c,rn_h,16)
    area=potential_sample(coex['u']['e'],charge,c,rn_h,5e-14,2e-8)['potential']
    second=coexistence(cr,.005,tol=5e-14,offset=2e-8)
    args=(second['u']['e'],second['u']['Q'],second['u']['c'],second['rn_h'])
    duplicate=first_law_check(*args,16)
    potential=potential_sample(*args,5e-14,2e-8)['potential']
    return dict(boundary='AdS',d=d,coefficients=cf,kappa=k,samples=rows,
                first_law_relative_discrepancy_d005=abs(potential/duplicate-1),
                first_law_relative_discrepancy=abs(area/integral-1))


def check_ads(a2, a6):
    """Recompute one closest AdS sample and its Table S5 diagnostics from scratch."""
    from checks.ads import check_family

    return check_family(ads_family(a2, a6, (.0002,)))


def compute_study(quick=False, workers=4, verify=False):
    """Recompute all six families and both entropy curves, returning one dictionary.

    Full uses the paper's 14 flat and 21 AdS samples. Quick uses d=0.002 in each family and reduced entropy grids (13 and 17
    points). Both use equal area for coexistence. The flat first-law
    check uses eight nodes in quick mode and sixteen in full mode.
    With verify=True also check the three branches, vary solver settings,
    reselect each nearest equilibrium, differentiate the static response at
    fixed mass and charge, and run independent projection and analytic tests.
    """
    if verify and quick:
        raise ValueError('Refinements require the complete publication grid')
    start=time.monotonic()
    jobs=[]
    families=[]
    checks=[]
    extra=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(a2,a6) in enumerate(FAMILIES):
            jobs.append(pool.submit(flat_family,a2,a6,QUICK_DISTANCES if quick else FLAT_DISTANCES[i],quick))
            jobs.append(pool.submit(ads_family,a2,a6,QUICK_DISTANCES if quick else ADS_DISTANCES))
        if verify:
            from checks.response import review_family
            from checks.precision import check_precision
            from checks.metric import check_metric
            from checks import ads as ads_checks
            from checks import flat as flat_checks
            from checks.independent import run_checks
            test_job=pool.submit(run_checks)
            response_jobs={}
            precision_jobs={}
        for future in as_completed(jobs):
            family=future.result()
            families.append(family)
            if verify:
                check_metric(family)
                module=ads_checks if family['boundary']=='AdS' else flat_checks
                extra.append(pool.submit(module.check_family,family))
                key=(family['boundary'],family['calibration']['a2'],family['calibration']['a6'])
                response_jobs[key]=pool.submit(review_family,family)
                precision_jobs[key]=pool.submit(check_precision,family)
            if family['calibration']['a2']==1. and family['calibration']['a6']==0.:
                if family['boundary']=='flat':
                    flat_curve=pool.submit(flat_entropy,family['calibration'],13 if quick else 49)
                else:
                    ads_curve=pool.submit(ads_entropy,family['calibration'],17 if quick else 81)
        print('Completing entropy and validation calculations',flush=True)
        entropy=[flat_curve.result(),ads_curve.result()]
        for job in as_completed(extra):
            check=job.result()
            key=(check['boundary'],check['a2'],check['a6'])
            check.update(response_jobs[key].result())
            check['precision']=precision_jobs[key].result()
            checks.append(check)
            print('Refined',check['boundary'],check['a2'],check['a6'],
                  'sensitivity (%)',check['sensitivity']['combined_percent'],flush=True)
        independent=test_job.result() if verify else None
    families.sort(key=lambda f:(f['boundary'],f['calibration']['a2'],f['calibration']['a6']))
    checks.sort(key=lambda c:(c['boundary'],c['a2'],c['a6']))
    return dict(mode='quick' if quick else ('verify' if verify else 'full'),families=families,entropy=entropy,
                checks=checks,independent=independent,seconds=time.monotonic()-start,
                conventions='Flat: M=1. AdS: L=1, r_c=0.3. Omega uses chi(infinity)=0.',
                computation='All values recomputed from ODEs in this invocation. No saved numerical data read.')
