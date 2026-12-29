# Tricritical

**Version 1.1.0** · [MIT License](LICENSE) · [Zenodo, all versions](https://doi.org/10.5281/zenodo.25735607)

Numerical code for *Tricritical Dynamics Reveal Black Hole Interior Geometry* by Fu-Guo Yang.

This program computes the growth rate of a radial perturbation outside a scalarized black hole. It uses that rate and a separate calibration at the onset of scalarization to predict the angular Kasner exponent near the singularity. An inward integration of the nonlinear field equations tests the prediction on 14 asymptotically flat and 21 anti-de Sitter (AdS) equilibria.

## Reproduce the study

Use Python 3.10 or later in a virtual environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python code/run.py --verify --workers 4
```

The complete run writes two vector figures, nine CSV tables and a detailed JSON report under `results/verify/`. The [reproduction guide](docs/REPRODUCTION.md) maps each file to the underlying calculation and lists results from the tested environment.

| Command | Calculation | Default output |
| --- | --- | --- |
| `python code/run.py --check` | Analytic limits and coefficient projections | `results/check/checks.json` |
| `python code/run.py --quick` | Six equilibria at $a_4-a_\ast=0.002$ with reduced entropy grids | `results/quick/` |
| `python code/run.py` | All 35 equilibria, both figures and three primary tables | `results/full/` |
| `python code/run.py --verify` | Full study, independent checks and sensitivity tests | `results/verify/` |

Use `--workers 1` for a single worker or `--output path` to choose a destination. Each run solves the equations afresh. The program reads no precomputed physical data or earlier outputs. The [figure previews](figures/) are provided for comparison. After installing NumPy, SciPy, Matplotlib and mpmath, the numerical runs need no network access or TeX installation.

## What changed in 1.1.0

- The interior integration reaches $r/r_H=10^{-12}$. Four radii record the scalar and metric, and four selected solutions undergo a second integration over the last ten decades in radius at 70-digit precision.
- Fixed-mass, fixed-charge variations of the static solutions test the relation between the growth rate and the entropy-potential curvature. Repeating the coexistence calculation tests how the choice of equilibrium affects the reconstruction.
- A separate RK45 integration from the horizon checks the scalar gradient and metric exponent on all 35 equilibria.
- All three AdS families now have radial node counts and Chebyshev checks of the growth rate. The AdS entropy calculation retains the small difference between horizon radii.

## Code and documentation

[run.py](code/run.py) selects the run mode, [settings.py](code/settings.py) specifies the coupling families and distances from tricriticality, and [workflow.py](code/workflow.py) coordinates the calculations.

| Directory | Calculation |
| --- | --- |
| [background/](code/background/) | Static fields, horizon regularity and fixed-mass shooting |
| [critical/](code/critical/) | Reissner–Nordström zero mode, source expansion through fifth order and calibration of $C$ |
| [coexistence/](code/coexistence/) | Equal-entropy phases, intermediate equilibria and first-law checks |
| [modes/](code/modes/) | Radial perturbations and growth rates in boundary time |
| [interior/](code/interior/) | Inward evolution, logarithmic scalar gradient and metric slope |
| [checks/](code/checks/) | Curvature, branch selection, node counts, spectral checks, precision and sensitivity |
| [outputs/](code/outputs/) | CSV tables and vector figures |

- [Function reference and algorithm guide](docs/Function_Guide.pdf) and [TeX source](docs/Function_Guide.tex)
- [Reproduction and numerical validation](docs/REPRODUCTION.md) and [tested dependencies](docs/requirements-tested.txt)
- [Figure definitions and numerical records](docs/FIGURES.md)

## License and citation

Copyright © 2026 Fu-Guo Yang. The software and its documentation are distributed under the [MIT License](LICENSE).

Please cite the accompanying paper and the software version used. [CITATION.cff](CITATION.cff) contains the software metadata. The [Zenodo DOI 10.5281/zenodo.25735607](https://doi.org/10.5281/zenodo.25735607) covers all versions. For an exact citation, select the corresponding release on Zenodo and use its version DOI.
