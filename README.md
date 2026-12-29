# Tricritical

**Software version 1.0.0** · [MIT License](LICENSE)

Numerical code for **Tricritical Dynamics Reveal Black Hole Interior Geometry** by Fu-Guo Yang.

The program reconstructs the angular Kasner exponent from the growth rate of a radial perturbation outside a scalarized black hole. It tests this prediction by integrating the nonlinear interior equations independently. The study covers three coupling families in both asymptotically flat and anti-de Sitter (AdS) spacetimes.

## Run the calculation

Use Python 3.10 or later with NumPy, SciPy and Matplotlib. From the repository root, run

```bash
python -m pip install -r requirements.txt
python code/run.py --check
python code/run.py --verify --workers 4
```

| Command | Calculation | Default output |
| --- | --- | --- |
| `python code/run.py --check` | Analytic limits and independent projections | `results/check/` |
| `python code/run.py --quick` | Six points at d = 0.002 and reduced entropy grids | `results/quick/` |
| `python code/run.py` | All 35 equilibria and both figures | `results/full/` |
| `python code/run.py --verify` | Complete study plus all checks for Tables S1–S5 | `results/verify/` |

Use `--workers 1` for a single worker or `--output path` to choose a destination. Each study writes numerical tables to `tables/`, vector plots to `figures/` and a detailed `results.json` report inside the output directory. A check-only run writes `checks.json`.

Every invocation recomputes the requested solutions from the field equations. The code reads no precomputed physical data, reports or plots. The PDFs in [figures/](figures/) are previews. Numerical runs require neither a network connection nor a TeX installation once the Python dependencies are installed.

## Find a calculation

[run.py](code/run.py) is the entry point. [settings.py](code/settings.py) lists the couplings and sampling grids. [workflow.py](code/workflow.py) runs the families and passes the computed solutions to the checks and outputs.

| Directory | Physical or numerical task |
| --- | --- |
| [background/](code/background/) | Static fields, regular horizon data and fixed-mass shooting |
| [critical/](code/critical/) | RN zero mode, source coefficients through fifth order and calibration of C |
| [coexistence/](code/coexistence/) | Equal-entropy phases, intermediate equilibria and first-law checks |
| [modes/](code/modes/) | Exterior perturbation equation and growth-rate matching |
| [interior/](code/interior/) | Inward integration, terminal scalar gradient and endpoint tests |
| [checks/](code/checks/) | Node counts, independent collocation, analytic limits and sensitivity scans |
| [outputs/](code/outputs/) | Numerical tables and vector figures |

Within each physical task, `flat.py` and `ads.py` implement the two boundary conditions. For example, compare [flat modes](code/modes/flat.py) and [AdS modes](code/modes/ads.py) for the exterior boundary conditions. The independent interior integrations are in [interior/](code/interior/).

## Documentation

- [Function reference and algorithm guide](docs/Function_Guide.pdf) and [editable TeX source](docs/Function_Guide.tex)
- [Reproduction steps, numerical checks and table definitions](docs/REPRODUCTION.md)
- [Figure descriptions and numerical records](docs/FIGURES.md)
- [Tested dependency versions](docs/requirements-tested.txt) and [citation metadata](CITATION.cff)

## License and citation

The numerical software and its documentation are distributed under the [MIT License](LICENSE). Copyright (c) 2026 Fu-Guo Yang.

When reporting results, please cite the software version used and the accompanying paper. The repository includes machine-readable [citation metadata](CITATION.cff).
