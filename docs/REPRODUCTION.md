# Reproduction and validation

## Complete calculation

With Python 3.12 and an activated virtual environment, run the following commands from the repository root.

```bash
python -m pip install -r docs/requirements-tested.txt
python code/run.py --verify --workers 7
```

The [tested environment](requirements-tested.txt) uses CPython 3.12.16. The number of workers changes the scheduling of independent integrations. All sample locations are set in [settings.py](../code/settings.py). The driver uses an output directory for each mode. Selecting a new directory with `--output` keeps previous runs separate.

The full verification produces six calibrations, 35 equilibria, 91 interior samples, six sensitivity summaries, two entropy curves (49 flat and 81 AdS samples) and two vector figures. The program builds every solution from its physical parameters. Any reference values in the tests are used only in assertions.

## Locate the results

All paths in this table are relative to `results/verify/` or the selected destination.

| Output | How to use it |
| --- | --- |
| `tables/calibration.csv` | Critical mass, charge, source coefficients and C for Tables S1 and S2 |
| `tables/reconstruction.csv` | Direct, dynamical and static estimates, signed discrepancies and individual factors for Fig. 1 and Tables S3 and S4 |
| `tables/tails.csv` | Interior sampling points, signs, flux bounds and gradient drift |
| `tables/sensitivity.csv` | Fixed-equilibrium variations and the combined sensitivity for Table S5 |
| `results.json` | Full family and entropy records, raw mode and root residuals, projection tests and refinement scans |
| `figures/time_geometry.pdf` | Fig. 1, the angular exponent against the dimensionless growth time |
| `figures/entropy_selection.pdf` | Fig. S1, the scaled entropy potential |

Match the families by `boundary`, `a2` and `a6`. The variable `d` is the quartic coupling minus its tricritical value. For Table S3 take the absolute values of `static_percent` and `dynamic_percent` at the smallest sampled d. Table S4 retains the sign of `dynamic_percent`. The percent columns already include the factor of 100.

The code uses the working precision of the critical parameters to set the quartic coupling. Subtracting two couplings rounded to the precision of the printed tables can shift a very small growth rate appreciably. The compact study uses the same source and reference figures as the standalone repository.

## Physical conventions

The even coupling is specified by $\ln Z=a_2\psi^2+a_4\psi^4+a_6\psi^6$. The scan uses the positive scalar branch and adjusts the charge independently at every sampled distance. The mass is fixed at $M=1$ in flat space. AdS uses $L=1$ and $r_c=0.3$. The time normalization is $\chi(\infty)=0$.

The critical RN mode fixes $b$ and $\mathcal D$. The quintic coefficient $v_\ast$ then fixes $C=4\mathcal Dv_\ast/b^4$ before the scalarized interior is integrated. The exterior mode gives $\Omega_u$ while the interior gives $\beta_u$. See [the figure guide](FIGURES.md) for the resulting observables.

## Comparison with the manuscript

The table lists absolute relative discrepancies in the angular exponent p.
The last column gives the combined sensitivity of p_dyn/p to the settings
varied at fixed equilibrium. All three numerical columns are percentages.

| Boundary | (a2, a6) | d | Static | Dynamical | Sensitivity |
| --- | --- | ---: | ---: | ---: | ---: |
| Flat | (1, 0) | 0.0001 | 0.245 | 0.239 | 0.000563 |
| Flat | (1.5, 0) | 0.0001 | 0.344 | 0.343 | 0.00147 |
| Flat | (1, 0.5) | 0.0001 | 0.411 | 0.394 | 0.000248 |
| AdS | (1, 0) | 0.0002 | 0.384 | 0.364 | 0.0288 |
| AdS | (1.5, 0) | 0.0002 | 0.403 | 0.401 | 0.0271 |
| AdS | (1, 0.5) | 0.0002 | 0.513 | 0.479 | 0.0269 |

Each row uses the smallest sampled distance d = a4 - a_star of one family.
The dynamical discrepancy decreases toward tricriticality in every family.
The largest-distance AdS point with (a2, a6) = (1, 0.5) has a signed
discrepancy of about -29.31%. Its closest point gives -0.479%.
The sub-percent result applies to the six closest points.

In reconstruction.csv, growth_ratio is Omega/(4 D v_star epsilon_u^4)
and gradient_ratio is b epsilon_u beta. Multiplying the first by the fourth
power of the second yields product_ratio = Omega beta^4/C. At the six
closest samples the individual ratios depart from unity by at most 0.095%
and 0.264%, respectively. The two corrections have opposite signs. The
gradient term makes the larger contribution after the fourth power.

## Independent checks

- The analytic RN-AdS limit and scalar-coupling derivative tests passed.
  In the primary flat family the fifth-order coefficients from the outer
  solution and its projection agree to within 2e-14 in absolute value.
  In the primary AdS family the source fit and zero-mode hierarchy give
  v_star values differing by 1.34e-8 or less in relative terms.
- At fixed mass and charge the two coexistence phases have equal horizon
  areas. On all 14 flat solutions a separate 16-node first-law quadrature
  gave absolute residuals below 4e-16 in mass units M = 1.
  In the primary AdS family the relative discrepancies in the potential
  barrier were 3.32e-8 at d = 0.005 and 6.76e-8 at d = 0.002.
- At all 14 flat points the zero-rate field has one node on the intermediate
  branch and none on the RN or larger-amplitude branch. The largest absolute
  difference between the intermediate Jacobi source and a centered source
  derivative at fixed horizon radius and charge was 1.14e-12.
- In the primary AdS family, Chebyshev degrees 50, 60, 70, 80 and 90 at
  d = 0.005, 0.002 and 0.0002 yield 15 independent radial eigenvalue
  calculations. Their largest relative difference from shooting was 0.00422%.
- At the first interior sample, all 35 trajectories had positive scalar,
  negative h and J, h_relative_bound below 5.77e-15 and J/h above 5.60.
  The supplement gives the continuation argument. At the recorded stops
  the beta values agreed within floating-point resolution. This check tests
  drift along a solution. Refining the integration controls tests separate
  numerical effects.

## Scope of the numerical sensitivities

The AdS scan uses nine source-fit windows and degrees per family, with
a separate tricritical tuning in each fit. Other variations cover critical
mode calibration, shooting radii, tolerances, horizon offsets and interior
integration settings. The largest AdS growth-rate variation is 0.0473%.
The sensitivity in the last column sums the absolute first-order
contributions from C, Omega and beta. It is conditional on the selected
equilibrium. It excludes branch-selection uncertainty and the physical
finite-amplitude correction. It does not give a rigorous total error bound.

The complete validation exports raw checks in results.json and full
working values in CSV files. The quick mode checks the execution path at d = 0.002. Use verification mode to reproduce Tables S1–S5.
