# Reproduction and validation

## Run the complete calculation

From the repository root, with an activated Python 3.12 virtual environment, run

```bash
python -m pip install -r docs/requirements-tested.txt
python code/run.py --verify --workers 7
```

The reference run used CPython 3.12.16 and the [pinned package versions](requirements-tested.txt). The worker count controls scheduling. Use `--workers 1` to run sequentially. Keep Python assertions enabled for verification. To keep results from multiple runs, give each run a separate `--output` directory. Last digits can vary with the platform and numerical libraries.

## Files and units

Output paths below are relative to `results/verify/` unless `--output` is set. Each table is in `tables/`. Use `boundary`, `a2` and `a6` to identify a family, then `d` to identify an equilibrium. Columns ending in `_percent` already include a factor of 100. Relative differences without that suffix are fractions.

| Table | Rows | Contents |
| --- | ---: | --- |
| `calibration.csv` | 6 | Critical mass, charge, radius, source coefficients, critical-mode amplitudes and $C$ |
| `reconstruction.csv` | 35 | Coexistence data, growth rate, scalar gradient, Kasner estimates and signed discrepancies |
| `tails.csv` | 140 | Fields, fluxes, gradient and metric at four radii per equilibrium |
| `curvature.csv` | 24 | Two distances and two differentiation steps per family |
| `nodes.csv` | 35 | Jacobi node counts for three branches, with a second step size for AdS |
| `collocation.csv` | 45 | Three AdS families at three distances and five polynomial degrees |
| `precision.csv` | 8 | Four interiors continued at 70 decimal digits with two step counts |
| `sensitivity.csv` | 6 | Sensitivity at fixed equilibrium and signed change after solving for coexistence again |
| `reselected.csv` | 6 | Alternate calibration, charge, amplitude, growth rate, gradient and exponent ratio |

`results.json` records the sampled solutions and diagnostics, including the entropy curves, source fits, root residuals, node locations and individual variations. See the [figure guide](FIGURES.md) for the PDFs in `figures/`.

The coupling is $\ln Z=a_2\psi^2+a_4\psi^4+a_6\psi^6$. Each [family](../code/settings.py) holds $a_2,a_6$ fixed and approaches the tricritical coupling $a_\ast$ from $d=a_4-a_\ast>0$. In flat space the mass is $M=1$. In AdS the radius is $L=1$ and the critical Reissner–Nordström (RN) horizon is $r_c=0.3$. The critical charge $Q_c$ then fixes the mass $M_c$ of that family. All growth rates use boundary time with $\chi(\infty)=0$.

At each $d$ the code chooses the charge $Q$ so that RN and the larger-amplitude scalarized equilibrium have the same mass, charge and horizon area. It finds the intermediate equilibrium $u$ at this mass and charge. At the closest AdS samples, $Q_c-Q$ ranges from $6.16\times10^{-12}$ to $8.25\times10^{-12}$. Use the full values in `Q_c`, `Q` and `a_star` to compare runs. The `Qc_minus_Q` column records this small difference directly.

## Reconstruction at the closest sampled equilibria

The critical RN mode supplies the logarithmic coefficient $b$ and the growth-rate coefficient $\mathcal D$. The exterior source expansion supplies $v_\ast$, giving $C=4\mathcal D v_\ast/b^4$ before the nonlinear interior is integrated. In flat space the code uses the zero-mode expansion directly. In AdS it fits the static source and checks the fit against the zero-mode expansion.

The static estimate uses the scalar charge in flat space and the normalizable scalar coefficient in AdS. The dynamical estimate uses the growing radial mode. The table reports the magnitudes of $100(p_{\rm stat}/p-1)$ and $100(p_{\rm dyn}/p-1)$. The last two columns refer to the ratio $p_{\rm dyn}/p$. All four result columns are percentages from the reference run.

| Boundary | $(a_2,a_6)$ | $d$ | Static | Dynamical | Fixed equilibrium | Reselected, signed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Flat | (1, 0) | 0.0001 | 0.245 | 0.239 | 0.000563 | −0.000339 |
| Flat | (1.5, 0) | 0.0001 | 0.344 | 0.343 | 0.00147 | −0.00616 |
| Flat | (1, 0.5) | 0.0001 | 0.411 | 0.394 | 0.000248 | −0.000762 |
| AdS | (1, 0) | 0.0002 | 0.384 | 0.364 | 0.0288 | +0.0158 |
| AdS | (1.5, 0) | 0.0002 | 0.403 | 0.401 | 0.0271 | −0.0233 |
| AdS | (1, 0.5) | 0.0002 | 0.513 | 0.479 | 0.0269 | +0.0125 |

The dynamical discrepancy decreases toward tricriticality in each family. For example, in AdS with $(a_2,a_6)=(1,0.5)$ the signed discrepancy changes from $-29.31\%$ at $d=0.02$ to $-0.479\%$ at $d=0.0002$. The six closest points characterize the small-amplitude regime.

In `reconstruction.csv`, `growth_ratio`, `gradient_ratio` and `product_ratio` satisfy

$$
\frac{\Omega_u\beta_u^4}{C}
=\frac{\Omega_u}{4\mathcal D v_\ast\varepsilon_u^4}
(b\varepsilon_u\beta_u)^4.
$$

The left side is `product_ratio`. On the right, the first factor is `growth_ratio` and the quantity in parentheses is `gradient_ratio`. The two factors on the right quantify the finite-amplitude corrections to the exterior and interior relations. At the closest samples they have opposite deviations from unity. The fourth power of the gradient ratio contributes the larger correction.

## How to interpret the tests

### Static solutions and radial modes

- **Calibration and coexistence.** The analytic RN–AdS limit and the independent zero-mode projections are in `results.json` under `independent`. A 16-node first-law quadrature tests entropy equality at all 14 flat points. Its largest absolute residual was $3.48\times10^{-16}$. In the primary AdS family, $(a_2,a_6)=(1,0)$, the entropy potential computed from the area and from the first law differed by $3.32\times10^{-8}$ at $d=0.005$ and $6.76\times10^{-8}$ at $d=0.002$ in relative terms.
- **Entropy curvature.** [response.py](../code/checks/response.py) varies the horizon amplitude $\varepsilon$ at fixed mass, charge and couplings. At $d=0.002$ and the closest point of each family, eighth-order centered differences use steps of $0.08\varepsilon_u$ and $0.12\varepsilon_u$. The product of the source and conjugate slopes divided by $\kappa$ gives $K_u$. The output `rate_ratio` is $\Omega_u/(-\mathcal D K_u)$ and `curvature_ratio` is $K_u/(-4v_\ast\varepsilon_u^4)$. The maximum absolute deviation of `rate_ratio` from unity decreased from 0.2152% at $d=0.002$ to 0.0255% at the nearest points.
- **Node counts.** The static Jacobi field is evaluated at fixed horizon radius and charge. Every sample gave zero nodes on RN, one on $u$ and zero on the larger-amplitude branch. The flat calculation integrates the Jacobi equation. The AdS calculation differentiates scalar profiles at steps $1.5\times10^{-4}$ and $7.5\times10^{-5}$. Only AdS has entries in the `_refined` columns.
- **AdS growth rates.** [Chebyshev collocation](../code/checks/ads.py) uses the same exterior background as shooting. It normalizes the regular field at the horizon, scales the rows and finds the root of the horizon equation independently of the shooting value. Degrees 50, 60, 70, 80 and 90 at $d=0.005,0.002,0.0002$ gave a maximum relative difference of about 0.00375% from shooting. The `residual` column measures the largest normalized row residual of the collocation equations.

### Interior evolution

[The interior solver](../code/interior/sampling.py) advances the nonlinear equations in $x=\ln(r_H/r)$ and records $r/r_H=10^{-2},10^{-4},10^{-8},10^{-12}$. The final sample gives $\beta_u=-r\psi'$ and $p=2/(3+\beta_u^2)$. At all 35 equilibria the sampled gradient was unchanged at double precision. The metric provides a check within the same integration. Using the values at $10^{-4}$ and $10^{-12}$ gives

$$
p_{\rm metric}=\frac{2}{2+\Delta\ln|N|/\Delta x}.
$$

The largest relative difference between the two determinations of $p$ was $4.44\times10^{-15}$ in the reference run.

A separate [metric integration](../code/checks/metric.py) starts with only the horizon radius, charge, scalar amplitude and theory parameters. It constructs a separate series at $x=2\times10^{-7}$ and evolves $\ln(-N)$, $-r\psi'$ and $\psi$ in $\ln x$ with RK45. In verification mode, `reconstruction.csv` contains `beta_rk45` and `p_rk45`, followed by their absolute relative differences from the flux result. The exponent comes from the slope of the integrated metric. This comparison tests the whole interior calculation with shared horizon data.

Strong redshift can make exponentials underflow in double precision. [precision.py](../code/checks/precision.py) repeats the continuation from $r/r_H=10^{-2}$ to $10^{-12}$ using mpmath and a separate fourth-order Runge–Kutta solver. It uses 70 decimal digits and both 500 and 1,000 steps. The four cases are flat $(1.5,0)$ at $d=0.01,0.0001$ and AdS $(1,0)$ at $d=0.02,0.0002$. Both solvers start from the same double-precision fields at $10^{-2}$. Across the three later radii, the largest relative difference in $\beta$ was $2.61\times10^{-16}$. This test concerns the continuation from the shared initial data.

### Two sensitivity calculations

`combined_percent` adds the absolute first-order contributions from changes in $C$, $\Omega_u$ and $\beta_u$ to the relative variation of $p_{\rm dyn}/p$. The growth-rate and interior tests hold the equilibrium fixed. `reselected_percent` compares a second solution with the baseline at the same $d$. It recalculates the calibration, solves again for coexistence and the intermediate equilibrium, and repeats the exterior and interior integrations. The signed change is $100[(p_{\rm dyn}/p)_{\rm repeat}/(p_{\rm dyn}/p)_{\rm baseline}-1]$. Its largest magnitude was 0.0233%. The two tests vary overlapping settings and should be reported separately. Both describe numerical sensitivity to the tested choices.
