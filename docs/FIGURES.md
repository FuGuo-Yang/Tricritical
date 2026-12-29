# Figures and captions

Run the following command from the repository root to regenerate both figures and perform the numerical checks.

```bash
python code/run.py --verify --workers 4
```

[The plotting functions](../code/outputs/plots.py) use the solutions computed during the run. The PDFs in [figures/](../figures/) are previews. The program writes new figures and numerical records under `results/verify/`.

| Preview | Generated PDF | Numerical records |
|---|---|---|
| [Fig. 1](../figures/time_geometry.pdf) | `figures/time_geometry.pdf` | `tables/calibration.csv` and `tables/reconstruction.csv` |
| [Fig. S1](../figures/entropy_selection.pdf) | `figures/entropy_selection.pdf` | `results.json`, under `entropy` |

## Fig. 1. Reconstructing the angular Kasner exponent

Each point represents a distinct intermediate equilibrium $u$ on the equal-entropy coexistence line. Within each family, the mass is fixed and the charge is adjusted as $d=a_4-a_\ast$ decreases toward zero. Here $a_\ast$ is the tricritical coupling. Open red symbols denote 14 asymptotically flat solutions and filled blue symbols denote 21 anti-de Sitter (AdS) solutions. Squares, circles and triangles identify $(a_2,a_6)=(1,0)$, $(1.5,0)$ and $(1,0.5)$, respectively.

The horizontal coordinate $Ct_u=C/\Omega_u$ measures the growth time $t_u$ of the exterior radial mode in units of $1/C$. Each family has its own calibration $C$, determined before integrating the scalarized interior. The upper panel compares the angular exponent $p$ from the interior logarithmic scalar gradient $\beta_u$ with the dashed prediction from the exterior growth rate $\Omega_u$.

$$
p=\frac{2}{3+\beta_u^2},\quad
p_{\mathrm{dyn}}=\frac{2}{3+\sqrt{C/\Omega_u}}.
$$

The lower panel shows the signed discrepancy $100(p_{\mathrm{dyn}}/p-1)$ in percent. Dotted lines connect flat samples and solid lines connect AdS samples. A negative value means the reconstruction underestimates $p$.

Join the two CSV tables on `boundary`, `a2` and `a6`. Divide `C` by `Omega` for the horizontal coordinate. The two panels use `p` and `dynamic_percent`. The files `tables/tails.csv` and `tables/sensitivity.csv` record interior endpoint checks and numerical sensitivities, respectively.

## Fig. S1. Entropy potential at coexistence

Open red squares and filled blue circles show selected static solutions for flat and AdS asymptotics, respectively, with $(a_2,a_6)=(1,0)$ and $d=0.002$. Each sequence varies the horizon scalar amplitude $\varepsilon$ at the mass and charge of coexistence. The entropy potential is $\Gamma=\psi_0\Pi-S$, where $\psi_0$ is the scalar source, $\Pi$ its conjugate and $S$ the entropy.

The cubic and quintic source coefficients $g$ and $v_5$ are evaluated at finite $d$. The linear response near onset is $\Pi\simeq\kappa\varepsilon$. The plot uses

$$
X=\frac{v_5\varepsilon^2}{|g|},\quad
\widehat\Gamma=\frac{v_5^2(\Gamma-\Gamma_{\mathrm{RN}})}{\kappa |g|^3}.
$$

The black curve shows the tricritical limit $\widehat\Gamma=X(4X-3)^2/96$. Its equal minima at $X=0$ and $3/4$ represent the Reissner–Nordström (RN) and scalarized (eq) phases. The maximum at $X=1/4$ identifies the intermediate equilibrium $u$ studied in Fig. 1.

In `results.json`, each entry in `entropy` includes a `boundary` label and a `samples` array. The plotted coordinates are `X` and `100 * Y`. The plot selects five of the 49 flat samples and five of the 81 AdS samples.
