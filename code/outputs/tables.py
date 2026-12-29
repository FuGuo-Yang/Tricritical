"""Scientific diagnostics and publication tables derived from the current run."""
import csv
from pathlib import Path


def summarize(study):
    """Return calibration, reconstruction, tail and optional refinement tables.

    All discrepancies in columns ending in 'percent' use percentage points.
    The growth and gradient ratios compare separate integrations to the two
    leading laws. The terminal-tail tests are independent of those laws.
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
            tables['reconstruction'].append(dict(
                **tag, a4=cal['a_star']+r['d'], Q=r['Q'] if flat else r['coexistence']['u']['Q'],
                epsilon_eq=r['epsilon_eq'], epsilon_u=e, Omega=rate, beta=beta,
                p=r['p'], p_dyn=r['p_dynamic'], p_stat=pstat,
                dynamic_percent=r['p_error_percent'], static_percent=100*(pstat/r['p']-1),
                growth_ratio=growth, gradient_ratio=gain, product_ratio=r['product_over_C'],
                matching_residual=r['mode']['residual']))
            samples = r['interior']['tail_samples']
            if len(samples) != (2 if flat else 3):
                raise ArithmeticError('Incomplete endpoint sequence')
            for sample in samples:
                if not (sample['h_relative_bound'] < 1 and
                        sample['beta']/(1+sample['h_relative_bound']) > 2 and
                        sample['positive_scalar_negative_fluxes']):
                    raise ArithmeticError(f'Tail criterion failed at {tag}')
                tables['tails'].append(dict(**tag, **sample,
                    beta_relative_drift=abs(sample['beta']/beta-1)))
    for check in study.get('checks', []):
        s = check['sensitivity']
        row = {key: check[key] for key in ('boundary','a2','a6')}
        row.update({k:s[k] for k in ('d','C_percent','Omega_percent','beta_percent','combined_percent')})
        tables.setdefault('sensitivity', []).append(row)
    return tables


def write_tables(study, destination):
    """Write full-precision CSV exports, one row per calibration, point or check."""
    for name, rows in summarize(study).items():
        with (Path(destination)/(name+'.csv')).open('w', newline='', encoding='utf-8') as fp:
            writer = csv.DictWriter(fp,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
