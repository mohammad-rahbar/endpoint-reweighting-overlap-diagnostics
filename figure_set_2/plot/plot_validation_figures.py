# -*- coding: utf-8 -*-

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


# -------------------------------
# Repository-relative paths
# -------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPRODUCED_FIGURE_DIR = ROOT / "figures" / "reproduced"

DATA_FILENAME = "multi_n_endpoint_validation.npz"
DATA_FILE = DATA_DIR / DATA_FILENAME


# -------------------------------
# Figure settings
# -------------------------------

def prl_style():
    mpl.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.3,
        "lines.markersize": 4.5,
        "legend.frameon": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "mathtext.fontset": "dejavuserif",
    })


def prl_figure(ncols=1, nrows=1, width_pt=246.0, hratio=0.7):
    inches_per_pt = 1.0 / 72.27
    fig_w = width_pt * inches_per_pt
    fig_h = hratio * fig_w * nrows

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(fig_w, fig_h),
        constrained_layout=False,
    )

    if isinstance(axes, np.ndarray):
        return fig, axes

    return fig, np.array([axes])


def prl_ax_minimal(ax):
    ax.tick_params(
        direction="in",
        which="both",
        top=False,
        right=False,
        bottom=True,
        left=True,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)


def add_inner_legend(ax, handles=None, labels=None, cfg=None, title=None):
    if cfg is None:
        cfg = {}

    leg = ax.legend(
        handles=handles,
        labels=labels,
        loc=cfg.get("loc", "upper left"),
        bbox_to_anchor=cfg.get("bbox_to_anchor", None),
        fontsize=cfg.get("fontsize", 7.4),
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="black",
        handlelength=cfg.get("handlelength", 1.2),
        borderpad=cfg.get("borderpad", 0.28),
        labelspacing=cfg.get("labelspacing", 0.22),
        handletextpad=cfg.get("handletextpad", 0.4),
        borderaxespad=cfg.get("borderaxespad", 0.25),
        title=title,
        title_fontsize=cfg.get("title_fontsize", cfg.get("fontsize", 7.4)),
    )
    leg.get_frame().set_linewidth(0.7)
    return leg


def save_figure(fig, path: Path, show: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        fig.tight_layout(pad=1.0)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    except Exception:
        fig.savefig(path, dpi=300, bbox_inches="tight")

    print(f"Saved figure: {path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


# -------------------------------
# Legend configurations
# -------------------------------

LEGEND_EST_CFG_1 = {
    "loc": "upper left",
    "bbox_to_anchor": (0.03, 0.58),
    "fontsize": 6.6,
    "handlelength": 1.4,
    "borderpad": 0.25,
    "labelspacing": 0.18,
    "handletextpad": 0.35,
    "borderaxespad": 0.18,
    "title_fontsize": 6.6,
}

LEGEND_N_CFG_1 = {
    "loc": "upper left",
    "bbox_to_anchor": (0.03, 0.88),
    "fontsize": 6.6,
    "handlelength": 1.4,
    "borderpad": 0.25,
    "labelspacing": 0.18,
    "handletextpad": 0.35,
    "borderaxespad": 0.18,
    "title_fontsize": 6.6,
}

LEGEND_EST_CFG_2 = {
    "loc": "upper left",
    "bbox_to_anchor": (0.03, 0.58),
    "fontsize": 6.8,
    "handlelength": 1.4,
    "borderpad": 0.25,
    "labelspacing": 0.18,
    "handletextpad": 0.35,
    "borderaxespad": 0.18,
    "title_fontsize": 6.8,
}

LEGEND_N_CFG_2 = {
    "loc": "upper left",
    "bbox_to_anchor": (0.03, 0.98),
    "fontsize": 6.6,
    "handlelength": 1.4,
    "borderpad": 0.25,
    "labelspacing": 0.18,
    "handletextpad": 0.35,
    "borderaxespad": 0.18,
    "title_fontsize": 6.6,
}

LEGEND_EST_CFG_3 = {
    "loc": "upper left",
    "bbox_to_anchor": (0.25, 0.98),
    "fontsize": 6.6,
    "handlelength": 1.4,
    "borderpad": 0.25,
    "labelspacing": 0.18,
    "handletextpad": 0.35,
    "borderaxespad": 0.18,
    "title_fontsize": 6.6,
}

LEGEND_N_CFG_3 = {
    "loc": "upper left",
    "bbox_to_anchor": (0.03, 0.98),
    "fontsize": 6.6,
    "handlelength": 1.4,
    "borderpad": 0.25,
    "labelspacing": 0.18,
    "handletextpad": 0.35,
    "borderaxespad": 0.18,
    "title_fontsize": 6.6,
}


# -------------------------------
# Error helper
# -------------------------------

def relative_error_curve(
    sampled_curve: np.ndarray,
    exact_curve: np.ndarray,
    zero_tol: float = 1e-14,
) -> np.ndarray:
    sampled_curve = np.asarray(sampled_curve, dtype=float)
    exact_curve = np.asarray(exact_curve, dtype=float)

    out = np.zeros_like(sampled_curve, dtype=float)

    for j in range(sampled_curve.size):
        if abs(exact_curve[j]) > zero_tol:
            out[j] = (
                abs(sampled_curve[j] - exact_curve[j])
                / abs(exact_curve[j])
            )
        else:
            out[j] = abs(sampled_curve[j] - exact_curve[j])

    return out


# -------------------------------
# Legend handles
# -------------------------------

def estimator_handles(estimator_colors):
    return [
        Line2D(
            [0],
            [0],
            color="black",
            linestyle="-",
            marker=None,
            label="Exact",
        ),
        Line2D(
            [0],
            [0],
            color=estimator_colors["fwd"],
            linestyle="-",
            marker=None,
            label="Forward FEP",
        ),
        Line2D(
            [0],
            [0],
            color=estimator_colors["bwd"],
            linestyle="-",
            marker=None,
            label="Backward FEP",
        ),
        Line2D(
            [0],
            [0],
            color=estimator_colors["redm"],
            linestyle="-",
            marker=None,
            label=r"$\widehat{\Delta F^*_{\mathcal {S}}}^{(-)}$",
        ),
        Line2D(
            [0],
            [0],
            color=estimator_colors["redp"],
            linestyle="-",
            marker=None,
            label=r"$\widehat{\Delta F^*_{\mathcal {S}}}^{(+)}$",
        ),
    ]


def error_estimator_handles(estimator_colors):
    return [
        Line2D(
            [0],
            [0],
            color=estimator_colors["fwd"],
            linestyle="-",
            marker=None,
            label="Forward FEP",
        ),
        Line2D(
            [0],
            [0],
            color=estimator_colors["bwd"],
            linestyle="-",
            marker=None,
            label="Backward FEP",
        ),
        Line2D(
            [0],
            [0],
            color=estimator_colors["redm"],
            linestyle="-",
            marker=None,
            label=r"$\widehat{\Delta F^*_{\mathcal {S}}}^{(-)}$",
        ),
        Line2D(
            [0],
            [0],
            color=estimator_colors["redp"],
            linestyle="-",
            marker=None,
            label=r"$\widehat{\Delta F^*_{\mathcal {S}}}^{(+)}$",
        ),
    ]


def sample_handles(sample_schedule, markers, linestyles):
    out = []

    for iN, N in enumerate(sample_schedule):
        out.append(
            Line2D(
                [0],
                [0],
                color="0.25",
                linestyle=linestyles[iN % len(linestyles)],
                marker=markers[iN % len(markers)],
                label=rf"$N={N}$",
            )
        )

    return out


def one_step_protocol_series(
    Cf: float,
    t_ramp: float,
    t_eq: float,
):
    t_vals = np.array([0.0, t_ramp, t_eq], dtype=float)
    c_vals = np.array([0.0, Cf, Cf], dtype=float)
    return t_vals, c_vals


# -------------------------------
# Main
# -------------------------------

def main():
    prl_style()

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "The required data archive was not found:\n"
            f"  {DATA_FILE}\n\n"
            "Run the generation script first from the repository root:\n"
            "  python3 figure_set_2/main/generate_validation_data.py"
        )

    REPRODUCED_FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(DATA_FILE, allow_pickle=False) as data:
        C_vals = data["C_vals"]
        sample_schedule = data["sample_schedule"].astype(int).tolist()
        markers = data["markers"].tolist()
        linestyles = data["linestyles"].tolist()

        DF_exact_all = data["DF_exact_all"]
        LOG_CHI2_EXACT_all = data["LOG_CHI2_EXACT_all"]

        FWD_mean = data["FWD_mean"]
        BWD_mean = data["BWD_mean"]
        REDM_mean = data["REDM_mean"]
        REDP_mean = data["REDP_mean"]
        CHI_mean = data["CHI_mean"]

        ERR_FWD = data["ERR_FWD"]
        ERR_BWD = data["ERR_BWD"]
        ERR_REDM = data["ERR_REDM"]
        ERR_REDP = data["ERR_REDP"]

        t_ramp = float(data["t_ramp"][0])
        t_eq = float(data["t_eq"][0])

    estimator_colors = {
        "fwd": "tab:blue",
        "bwd": "tab:orange",
        "redm": "tab:green",
        "redp": "tab:red",
    }

    est_handles = estimator_handles(estimator_colors)
    err_est_handles = error_estimator_handles(estimator_colors)
    n_handles = sample_handles(sample_schedule, markers, linestyles)

    S = len(sample_schedule)

    CHI_RELERR = np.array(
        [
            relative_error_curve(
                CHI_mean[iN],
                LOG_CHI2_EXACT_all,
            )
            for iN in range(S)
        ],
        dtype=float,
    )

    # ---------------- Plot 1: free energies ----------------

    fig1, axes1 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.84,
    )
    ax1 = axes1[0]

    ax1.plot(C_vals, DF_exact_all, "-k")

    for iN, N in enumerate(sample_schedule):
        mk = markers[iN % len(markers)]
        ls = linestyles[iN % len(linestyles)]

        ax1.plot(
            C_vals,
            FWD_mean[iN],
            color=estimator_colors["fwd"],
            marker=mk,
            linestyle=ls,
        )
        ax1.plot(
            C_vals,
            BWD_mean[iN],
            color=estimator_colors["bwd"],
            marker=mk,
            linestyle=ls,
        )
        ax1.plot(
            C_vals,
            REDM_mean[iN],
            color=estimator_colors["redm"],
            marker=mk,
            linestyle=ls,
        )
        ax1.plot(
            C_vals,
            REDP_mean[iN],
            color=estimator_colors["redp"],
            marker=mk,
            linestyle=ls,
        )

    prl_ax_minimal(ax1)
    ax1.set_xlabel(r"$C_f$")
    ax1.set_ylabel(r"$\Delta F^*_\mathcal {S}$")

    leg1a = add_inner_legend(
        ax1,
        handles=est_handles,
        cfg=LEGEND_EST_CFG_1,
        title="Estimator",
    )
    ax1.add_artist(leg1a)

    add_inner_legend(
        ax1,
        handles=n_handles,
        cfg=LEGEND_N_CFG_1,
        title=r"Sampling",
    )

    save_figure(
        fig1,
        REPRODUCED_FIGURE_DIR / "free_energy_vs_final_coupling.png",
        show=False,
    )

    # ---------------- Plot 2: chi divergence ----------------

    fig2, axes2 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.74,
    )
    ax2 = axes2[0]

    ax2.plot(C_vals, LOG_CHI2_EXACT_all, "-k")

    for iN, N in enumerate(sample_schedule):
        mk = markers[iN % len(markers)]
        ls = linestyles[iN % len(linestyles)]

        ax2.plot(
            C_vals,
            CHI_mean[iN],
            color="tab:purple",
            marker=mk,
            linestyle=ls,
        )

    prl_ax_minimal(ax2)
    ax2.set_xlabel(r"$C_f$")
    ax2.set_ylabel(r"$\log(1+\chi^2)$")

    chi_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            linestyle="-",
            marker=None,
            label="Exact",
        ),
        Line2D(
            [0],
            [0],
            color="tab:purple",
            linestyle="-",
            marker=None,
            label="Sampled",
        ),
    ]

    leg2a = add_inner_legend(
        ax2,
        handles=chi_handles,
        cfg=LEGEND_EST_CFG_2,
        title="Curve",
    )
    ax2.add_artist(leg2a)

    add_inner_legend(
        ax2,
        handles=n_handles,
        cfg=LEGEND_N_CFG_2,
        title=r"Sampling",
    )

    save_figure(
        fig2,
        REPRODUCED_FIGURE_DIR / "chi_squared_divergence_vs_final_coupling.png",
        show=False,
    )

    # ---------------- Plot 3: free-energy relative errors ----------------

    fig3, axes3 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.78,
    )
    ax3 = axes3[0]

    for iN, N in enumerate(sample_schedule):
        mk = markers[iN % len(markers)]
        ls = linestyles[iN % len(linestyles)]

        ax3.plot(
            C_vals,
            ERR_FWD[iN],
            color=estimator_colors["fwd"],
            marker=mk,
            linestyle=ls,
        )
        ax3.plot(
            C_vals,
            ERR_BWD[iN],
            color=estimator_colors["bwd"],
            marker=mk,
            linestyle=ls,
        )
        ax3.plot(
            C_vals,
            ERR_REDM[iN],
            color=estimator_colors["redm"],
            marker=mk,
            linestyle=ls,
        )
        ax3.plot(
            C_vals,
            ERR_REDP[iN],
            color=estimator_colors["redp"],
            marker=mk,
            linestyle=ls,
        )

    prl_ax_minimal(ax3)
    ax3.set_xlabel(r"$C_f$")
    ax3.set_ylabel(r"$\varepsilon_{\mathrm{rel}}$")

    leg3a = add_inner_legend(
        ax3,
        handles=err_est_handles,
        cfg=LEGEND_EST_CFG_3,
        title="Estimator",
    )
    ax3.add_artist(leg3a)

    add_inner_legend(
        ax3,
        handles=n_handles,
        cfg=LEGEND_N_CFG_3,
        title=r"Sampling",
    )

    save_figure(
        fig3,
        REPRODUCED_FIGURE_DIR / "free_energy_relative_error_vs_final_coupling.png",
        show=False,
    )

    # ---------------- Plot 4: one-step protocol ----------------

    fig4, axes4 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.68,
    )
    ax4 = axes4[0]

    Cf_protocol = float(C_vals[-1])

    t_protocol, C_protocol = one_step_protocol_series(
        Cf_protocol,
        t_ramp=t_ramp,
        t_eq=t_eq,
    )

    ax4.plot(t_protocol, C_protocol, "-k")
    ax4.plot(t_protocol, C_protocol, "o", color="black", ms=3.0)

    prl_ax_minimal(ax4)
    ax4.set_xlabel(r"$t$")
    ax4.set_ylabel(r"$C(t)$")

    save_figure(
        fig4,
        REPRODUCED_FIGURE_DIR / "one_step_coupling_protocol.png",
        show=False,
    )

    # ---------------- Plot 5: chi-squared relative errors ----------------

    fig5, axes5 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.78,
    )
    ax5 = axes5[0]

    for iN, N in enumerate(sample_schedule):
        mk = markers[iN % len(markers)]
        ls = linestyles[iN % len(linestyles)]

        ax5.plot(
            C_vals,
            CHI_RELERR[iN],
            color="tab:purple",
            marker=mk,
            linestyle=ls,
        )

    prl_ax_minimal(ax5)
    ax5.set_xlabel(r"$C_f$")
    ax5.set_ylabel(r"$\Delta \chi_{\mathrm{rel}}$")

    add_inner_legend(
        ax5,
        handles=n_handles,
        cfg=LEGEND_N_CFG_2,
        title=r"Sampling",
    )

    save_figure(
        fig5,
        REPRODUCED_FIGURE_DIR / "chi_squared_relative_error_vs_final_coupling.png",
        show=False,
    )


if __name__ == "__main__":
    main()