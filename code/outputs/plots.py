"""Publication plots from in-memory solutions. No TeX installation required."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


def configure():
    """Set serif labels, embedded TrueType fonts and inward ticks."""
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
        "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": .6, "xtick.direction": "in", "ytick.direction": "in",
        "legend.frameon": False, "savefig.facecolor": "white", "pdf.fonttype": 42,
    })


def time_geometry(families, destination):
    """Show measured p and signed reconstruction discrepancy against C/Omega."""
    configure()
    fig = plt.figure(figsize=(3.55, 2.36))
    ax = fig.add_axes([.15, .42, .76, .56])
    er = fig.add_axes([.15, .17, .76, .25], sharex=ax)
    shapes = {(1., 0.): "s", (1.5, 0.): "o", (1., .5): "^"}
    xx = []
    for family in families:
        cal = family["calibration"]
        rows = family["rows"]
        filled = family["boundary"] == "AdS"
        color = "#236ba0" if filled else "#b33442"
        marker = shapes[cal["a2"], cal["a6"]]
        x = np.array([cal["C"]/r["Omega"] for r in rows])
        order = np.argsort(x)
        p = np.array([r["p"] for r in rows])[order]
        diff = np.array([r["p_error_percent"] for r in rows])[order]
        x = x[order]
        xx.extend(x)
        style = dict(color=color, marker=marker, mfc=color if filled else "white",
                     mec=color, ms=3.2, mew=.65, lw=.6)
        ax.loglog(x, p, ls="none", **style)
        er.semilogx(x, diff, ls="-" if filled else ":", **style)
    grid = np.geomspace(min(xx)*.78, max(xx)*1.3, 400)
    ax.loglog(grid, 2/(3+np.sqrt(grid)), ls="--", color=".28", lw=.85, zorder=0)
    ax.set_xlim(grid[0],grid[-1])
    ax.set_ylabel(r"$p$")
    ax.tick_params(labelbottom=False)
    ax.yaxis.set_label_position("right")
    er.yaxis.set_label_position("right")
    er.axhline(0, color=".45", lw=.6, ls="--", zorder=0)
    er.set_xlabel(r"$Ct_u=C/\Omega_u$", labelpad=1)
    er.set_ylabel(r"$p_{\mathrm{dyn}}/p-1$", labelpad=1)
    er.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    if len(xx) > 6:
        er.set_yticks([-30,-15,0])
        er.set_ylim(-34,5)
    handles = [Line2D([], [], color=".22", marker=m, ls="none", ms=3,
                      label=rf"$({a:g},{b:g})$") for (a,b),m in shapes.items()]
    families_key = ax.legend(handles=handles, title=r"$(a_2,a_6)$", fontsize=7, title_fontsize=7,
              handletextpad=.25, loc="upper right", labelspacing=.15, borderpad=.05)
    ax.add_artist(families_key)
    boundary_key = [
        Line2D([], [], ls=":", lw=.65, color="#b33442", marker="o", ms=3.1,
               markerfacecolor="white", markeredgewidth=.65, label="Flat"),
        Line2D([], [], ls="-", lw=.65, color="#236ba0", marker="o", ms=3.1,
               markerfacecolor="#236ba0", markeredgewidth=.65, label="AdS"),
    ]
    ax.legend(handles=boundary_key, fontsize=7, loc='lower left',
              bbox_to_anchor=(.0,.20), handlelength=1.35, handletextpad=.4,
              borderpad=.15, labelspacing=.2)
    ax.text(.07,.12,r"$p_{\mathrm{dyn}}$", transform=ax.transAxes, color=".23", fontsize=8)
    ax.plot([.015,.06],[.15,.15], transform=ax.transAxes, color=".23", ls="--", lw=.85)
    fig.savefig(Path(destination)/"time_geometry.pdf", bbox_inches="tight", pad_inches=.035)
    plt.close(fig)


def entropy_selection(curves, destination):
    """Plot selected recalculated equilibrium potentials and the limiting curve."""
    configure()
    fig, ax = plt.subplots(figsize=(3.65, 2.12))
    x = np.linspace(0, 1, 601)
    ax.plot(x, 100*x*(4*x-3)**2/96, color="black", lw=.9)
    for curve, marker, color in zip(curves, ["s","o"], ["#b33442","#236ba0"]):
        xs = np.array([s["X"] for s in curve["samples"]])
        ys = np.array([s["Y"] for s in curve["samples"]])
        targets = np.arange(.14,1,.2) if marker=="s" else np.arange(.05,1,.2)
        indices = np.unique(np.argmin(abs(xs[:,None]-targets), axis=0))
        ax.plot(xs[indices], 100*ys[indices], ls="none", marker=marker, ms=3.8,
                mfc="white" if marker=="s" else color, mec=color, mew=.8)
    ax.axhline(0, color=".7", lw=.5, zorder=0)
    ax.set(xlabel=r"$X$", ylabel=r"$10^2\widehat{\Gamma}$", xlim=(0,1), ylim=(-.055,1.23))
    ax.set_xticks([0,.25,.5,.75,1], ["0",r"$1/4$",r"$1/2$",r"$3/4$","1"])
    ax.set_yticks([0,.5,1])
    for label,xy,offset in [("RN",(0,0),(16,4)),("u",(.25,100/96),(0,5)),("eq",(.75,0),(0,6))]:
        ax.annotate(r"$\mathrm{"+label+"}$",xy,offset,textcoords="offset points",
                    va="bottom",ha="center")
    fig.savefig(Path(destination)/"entropy_selection.pdf", bbox_inches="tight", pad_inches=.035)
    plt.close(fig)


def generate(results, destination):
    """Write the two figures from a freshly computed result dictionary."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    time_geometry(results["families"], destination)
    entropy_selection(results["entropy"], destination)
