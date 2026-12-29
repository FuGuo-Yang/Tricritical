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

Each point represents a distinct intermediate equilibrium $u$ on the equal-entropy coexistence line. The lines connecting samples follow a family of static solutions. They do not trace the time evolution of a single black hole. Within each family, the mass is fixed and the charge is adjusted as $d=a_4-a_\ast$ decreases toward zero. Here $a_\ast$ is the tricritical coupling. Open red symbols denote 14 asymptotically flat solutions and filled blue symbols denote 21 anti-de Sitter (AdS) solutions. Squares, circles and triangles identify $(a_2,a_6)=(1,0)$, $(1.5,0)$ and $(1,0.5)$, respectively.

The horizontal coordinate $Ct_u=C/\Omega_u$ measures the growth time $t_u$ of the exterior radial mode in units of $1/C$. Each family has its own calibration $C$, determined before integrating the scalarized interior. The symbols in the upper panel use the interior logarithmic gradient $\beta_u=-r\,d\psi/dr$ at $r/r_H=10^{-12}$ to determine the angular Kasner exponent $p$. The dashed curve gives the prediction from the exterior growth rate $\Omega_u$.

$$
p=\frac{2}{3+\beta_u^2},\quad
p_{\mathrm{dyn}}=\frac{2}{3+\sqrt{C/\Omega_u}}.
$$

The lower panel shows the signed discrepancy $100(p_{\mathrm{dyn}}/p-1)$ in percent. Dotted lines connect flat samples and solid lines connect AdS samples. A negative value means the reconstruction underestimates $p$.

Join the two CSV tables on `boundary`, `a2` and `a6`. Divide `C` by `Omega` for the horizontal coordinate. The two panels use `p` and `dynamic_percent`. As a cross-check, `p_metric` uses the slope of $\ln|N|$ against $\ln(r_H/r)$ between $r/r_H=10^{-4}$ and $10^{-12}$ in the same inward integration. The four recorded radii are in `tables/tails.csv`. The [validation guide](REPRODUCTION.md) explains how the two sensitivity tests affect the ratio in the lower panel.

## Fig. S1. Entropy potential at coexistence

Open red squares and filled blue circles show selected static solutions for flat and AdS asymptotics, respectively, with $(a_2,a_6)=(1,0)$ and $d=0.002$. The scalar source is allowed to vary along each sequence. At each horizon scalar amplitude $\varepsilon$, the calculation holds the mass and charge at their coexistence values. The entropy potential is $\Gamma=\psi_0\Pi-S$, where $\psi_0$ is the scalar source, $\Pi$ its conjugate and $S$ the entropy.

The cubic and quintic source coefficients $g$ and $v_5$ are evaluated at finite $d$. The linear response near onset is $\Pi\simeq\kappa\varepsilon$. The plot uses

$$
X=\frac{v_5\varepsilon^2}{|g|},\quad
\widehat\Gamma=\frac{v_5^2(\Gamma-\Gamma_{\mathrm{RN}})}{\kappa |g|^3}.
$$

The black curve shows the tricritical limit $\widehat\Gamma=X(4X-3)^2/96$. Its equal minima at $X=0$ and $3/4$ represent the Reissner–Nordström (RN) and scalarized (eq) phases. The maximum at $X=1/4$ represents the intermediate equilibrium $u$ in this limit. At the plotted $d=0.002$, the computed values $(X_u,X_{\rm eq})$ are approximately $(0.2489,0.7470)$ for flat space and $(0.2480,0.7443)$ for AdS.

In `results.json`, each entry in `entropy` includes a `boundary` label and a `samples` array. The plotted coordinates are `X` and `100 * Y`. The plotting code selects the samples closest in $X$ to the following targets.

| Boundary | Samples | Target $X$ values |
| --- | ---: | --- |
| Flat | 49 | 0.14, 0.34, 0.54, 0.74, 0.94 |
| AdS | 81 | 0.05, 0.25, 0.45, 0.65, 0.85 |
