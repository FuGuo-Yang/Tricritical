"""Scientific diagnostics and publication tables derived from the current run."""
import csv
import math
from pathlib import Path


def summarize(study):
    """Return calibration, reconstruction, tail and optional refinement tables.

    All discrepancies in columns ending in 'percent' use percentage points.
    The growth and gradient ratios compare separate integrations to the two
    leading laws. The metric slope tests the geometry in the same run.
    """
    tables = {name: [] for name in ('calibration', 'reconstruction', 'tails')}
    for family in study['families']:
        cal = family['calibration']
        flat = family['boundary'] == 'flat'
        group = dict(boundary=family['boundary'], a2=cal['a2'], a6=cal['a6'])
        cr, h = cal['critical'], cal['hierarchy']
        tables['calibration'].append(dict(
            **group, M_c=1. if flat else cr['Mc'], Q_c=cr['q'] if flat else cr['Qc'],
            r_c=cal['r_c'] if flat else cr['h'], a_star=cal['a_star'], v_star=cal['v'],
            alpha=h['alpha'] if flat else cr['Qc'] * cr['source_Q_slope'],
            g_slope=cal['g_slope'] if flat else -h['c4'],
            kappa=h['kappa'] if flat else 3*cal['A']/h['Tc'],
            sigma=cal.get('sigma'), A=cal.get('A'), b=cal['b'], D=cal['D'], C=cal['C']))
        for r in family['rows']:
            tag = dict(**group, d=r['d'])
            beta, rate, e = r['beta'], r['Omega'], r['epsilon_u']
            if not (0 < e < r['epsilon_eq'] and min(rate,beta,cal['C']) > 0):
                raise ArithmeticError(f'Unphysical branch or rate at {tag}')
            growth = rate/(4*cal['D']*cal['v']*e**4)
            gain = cal['b']*e*beta
            pstat = 2/(3+r['beta_static']**2)
            q = r['Q'] if flat else r['coexistence']['u']['Q']
            horizon = 1/r['exterior']['massH'] if flat else r['coexistence']['u']['h']
            inside = r['interior']
            tables['reconstruction'].append(dict(
                **tag, a4=cal['a_star']+r['d'], Q=q,
                Qc_minus_Q=tables['calibration'][-1]['Q_c']-q, r_H=horizon,
                epsilon_eq=r['epsilon_eq'], epsilon_u=e, Omega=rate, beta=beta,
                p=r['p'], p_dyn=r['p_dynamic'], p_stat=pstat,
                p_metric=inside['p_metric'], metric_relative_difference=inside['p_metric_relative_difference'],
                beta_relative_drift=inside['tail_drift'],
                dynamic_percent=r['p_error_percent'], static_percent=100*(pstat/r['p']-1),
                growth_ratio=growth, gradient_ratio=gain, product_ratio=r['product_over_C'],
                matching_residual=r['mode']['residual'], **r.get('metric_check', {})))
            samples = inside['tail_samples']
            radii = (1e-2, 1e-4, 1e-8, 1e-12)
            if len(samples) != len(radii):
                raise ArithmeticError(f'Incomplete interior sequence at {tag}')
            for sample, radius in zip(samples, radii):
                if not (math.isclose(sample['r_over_rH'], radius, rel_tol=1e-10)
                        and sample['positive_scalar_negative_fluxes']
                        and math.isfinite(sample['log_abs_N'])):
                    raise ArithmeticError(f'Invalid interior sample at {tag}')
                tables['tails'].append(dict(**tag, **sample,
                    beta_relative_drift=abs(sample['beta']/beta-1)))
    for check in study.get('checks', []):
        group = {key: check[key] for key in ('boundary','a2','a6')}
        s = check['sensitivity']
        summary = {key:s[key] for key in ('d','C_percent','Omega_percent','beta_percent','combined_percent')}
        summary['reselected_percent'] = check['end_to_end']['change_percent']
        tables.setdefault('sensitivity', []).append(dict(**group, **summary))
        tables.setdefault('reselected', []).append(dict(**group, **check['end_to_end']))
        for sample in check['curvature']:
            tables.setdefault('curvature', []).append(dict(**group, **sample))
        for sample in check['precision']:
            tables.setdefault('precision', []).append(dict(**group, **sample))
        for sample in check.get('collocation', []):
            tables.setdefault('collocation', []).append(dict(**group, **sample))
        for sample in check['nodes']:
            counts = sample['counts']
            repeat = sample.get('counts_refined', {})
            rec = dict(**group, d=sample['d'], **counts)
            for name in ('RN', 'u', 'eq'):
                rec[name+'_refined'] = repeat.get(name)
            tables.setdefault('nodes', []).append(rec)
    return tables


def write_tables(study, destination):
    """Write full-precision CSV exports, one row per calibration, point or check."""
    for name, rows in summarize(study).items():
        with (Path(destination)/(name+'.csv')).open('w', newline='', encoding='utf-8') as fp:
            writer = csv.DictWriter(fp,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
