# -*- coding: utf-8 -*-

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


# -------------------------------
# Repository-relative paths
# -------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPRODUCED_FIGURE_DIR = ROOT / "figures" / "reproduced"

DATA_FILENAME = "recursive_endpoint_validation.npz"
DATA_FILE = DATA_DIR / DATA_FILENAME


# -------------------------------
# Global figure settings
# -------------------------------

FIG_WIDTH_PT = 246.0
FIG_HRATIO = 0.78
COUPLING_TICK_STEP = 0.5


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


def prl_figure(
    ncols=1,
    nrows=1,
    width_pt=FIG_WIDTH_PT,
    hratio=FIG_HRATIO,
):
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


def set_coupling_xticks(
    ax,
    xvals,
    step=COUPLING_TICK_STEP,
    pad_frac=0.03,
):
    xvals = np.asarray(xvals, dtype=float)
    xmin = np.min(xvals)
    xmax = np.max(xvals)

    tick_min = np.floor(xmin / step) * step
    tick_max = np.ceil(xmax / step) * step
    ticks = np.arange(tick_min, tick_max + 0.5 * step, step)

    xrng = xmax - xmin

    if xrng == 0:
        pad = step * 0.3
    else:
        pad = pad_frac * xrng

    ax.set_xticks(ticks)
    ax.set_xlim(xmin - pad, xmax + pad)


def add_inner_legend(ax, cfg):
    leg = ax.legend(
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


def relative_error(
    sampled: np.ndarray,
    exact: np.ndarray,
    zero_tol: float = 1e-14,
) -> np.ndarray:
    sampled = np.asarray(sampled, dtype=float)
    exact = np.asarray(exact, dtype=float)

    out = np.zeros_like(sampled, dtype=float)

    mask = np.abs(exact) > zero_tol
    out[mask] = np.abs(sampled[mask] - exact[mask]) / np.abs(exact[mask])
    out[~mask] = np.abs(sampled[~mask] - exact[~mask])

    return out


# -------------------------------
# Legend settings
# -------------------------------

LEGEND_CFG_1 = {
    "loc": "upper left",
    "bbox_to_anchor": (0.73, 0.98),
    "fontsize": 6.9,
    "handlelength": 1.1,
    "borderpad": 0.25,
    "labelspacing": 0.20,
    "handletextpad": 0.35,
    "borderaxespad": 0.20,
}

LEGEND_CFG_2 = {
    "loc": "upper left",
    "bbox_to_anchor": (0.03, 0.98),
    "fontsize": 7.0,
    "handlelength": 1.3,
    "borderpad": 0.25,
    "labelspacing": 0.20,
    "handletextpad": 0.35,
    "borderaxespad": 0.20,
}

LEGEND_CFG_3 = {
    "loc": "upper left",
    "bbox_to_anchor": (0.39, 0.98),
    "fontsize": 6.9,
    "handlelength": 1.1,
    "borderpad": 0.25,
    "labelspacing": 0.20,
    "handletextpad": 0.35,
    "borderaxespad": 0.20,
}

LEGEND_CFG_4 = {
    "loc": "upper left",
    "bbox_to_anchor": (0.55, 0.98),
    "fontsize": 6.9,
    "handlelength": 1.1,
    "borderpad": 0.25,
    "labelspacing": 0.20,
    "handletextpad": 0.35,
    "borderaxespad": 0.20,
}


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
            "  python figure_set_3/main/generate_validation_data.py"
        )

    REPRODUCED_FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(DATA_FILE, allow_pickle=False) as data:
        C_vals = data["C_vals"]

        Cf_reg_arr = data["Cf_reg_arr"]
        DF_exact_reg = data["DF_exact_reg"]
        DF_fwd_hit_reg = data["DF_fwd_hit_reg"]
        DF_red_minus_hit_reg = data["DF_red_minus_hit_reg"]
        DF_red_plus_hit_reg = data["DF_red_plus_hit_reg"]

        LOG_CHI2_SAMPLED_reg = data["LOG_CHI2_SAMPLED_reg"]
        LOG_CHI2_EXACT_reg = data["LOG_CHI2_EXACT_reg"]

        N_FWD_hit_reg = data["N_FWD_hit_reg"]
        N_RED_MINUS_hit_reg = data["N_RED_MINUS_hit_reg"]
        N_RED_PLUS_hit_reg = data["N_RED_PLUS_hit_reg"]

        ERR_fwd_hit_reg = data["ERR_fwd_hit_reg"]
        ERR_red_minus_hit_reg = data["ERR_red_minus_hit_reg"]
        ERR_red_plus_hit_reg = data["ERR_red_plus_hit_reg"]

        t_ramp = float(data["t_ramp"][0])
        t_eq = float(data["t_eq"][0])

    CHI_RELERR_reg = relative_error(
        LOG_CHI2_SAMPLED_reg,
        LOG_CHI2_EXACT_reg,
    )

    t_list = [0.0]
    c_list = [float(C_vals[0])]
    t_offset = 0.0

    for j in range(1, len(C_vals)):
        Ci = float(C_vals[j - 1])
        Cf = float(C_vals[j])

        t_list.append(t_offset)
        c_list.append(Ci)

        t_list.append(t_offset + t_ramp)
        c_list.append(Cf)

        t_list.append(t_offset + t_eq)
        c_list.append(Cf)

        t_offset += t_eq

    t_protocol = np.array(t_list, dtype=float)
    C_protocol = np.array(c_list, dtype=float)

    # ---------------- Plot 1: selected estimates at threshold ----------------

    fig1, axes1 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.84,
    )
    ax1 = axes1[0]

    ax1.plot(Cf_reg_arr, DF_exact_reg, "-k", label="Exact")
    ax1.plot(Cf_reg_arr, DF_fwd_hit_reg, "o", label="Forward FEP")
    ax1.plot(
        Cf_reg_arr,
        DF_red_minus_hit_reg,
        "s",
        label=r"$\widehat{\Delta F^*_{\mathcal{S}}}^{(-)}$",
    )
    ax1.plot(
        Cf_reg_arr,
        DF_red_plus_hit_reg,
        "^",
        label=r"$\widehat{\Delta F^*_{\mathcal{S}}}^{(+)}$",
    )

    prl_ax_minimal(ax1)
    ax1.set_xlabel(r"$C_f$")
    ax1.set_ylabel(r"$\Delta F^*_\mathcal{S}$")
    set_coupling_xticks(ax1, Cf_reg_arr)
    add_inner_legend(ax1, LEGEND_CFG_1)

    save_figure(
        fig1,
        REPRODUCED_FIGURE_DIR / "free_energy_vs_final_coupling_no_backward_fep.png",
        show=False,
    )

    # ---------------- Plot 2: sampled and exact divergence ----------------

    fig2, axes2 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.74,
    )
    ax2 = axes2[0]

    ax2.plot(
        Cf_reg_arr,
        LOG_CHI2_EXACT_reg,
        "-k",
        label="Exact",
    )
    ax2.plot(
        Cf_reg_arr,
        LOG_CHI2_SAMPLED_reg,
        "s--",
        color="tab:purple",
        label="Sampled",
    )

    prl_ax_minimal(ax2)
    ax2.set_xlabel(r"$C_f$")
    ax2.set_ylabel(r"$\sum_k \log(1+\chi_k^2)$")
    set_coupling_xticks(ax2, Cf_reg_arr)
    add_inner_legend(ax2, LEGEND_CFG_2)

    save_figure(
        fig2,
        REPRODUCED_FIGURE_DIR / "cumulative_log_chi_squared_vs_final_coupling.png",
        show=False,
    )

    # ---------------- Plot 3: sample size at threshold ----------------

    fig3, axes3 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.78,
    )
    ax3 = axes3[0]

    ax3.plot(
        Cf_reg_arr,
        N_FWD_hit_reg,
        "o-",
        label="Forward FEP",
    )
    ax3.plot(
        Cf_reg_arr,
        N_RED_MINUS_hit_reg,
        "s-",
        label=r"$\widehat{\Delta F^*_{\mathcal{S}}}^{(-)}$",
    )
    ax3.plot(
        Cf_reg_arr,
        N_RED_PLUS_hit_reg,
        "^-",
        label=r"$\widehat{\Delta F^*_{\mathcal{S}}}^{(+)}$",
    )

    prl_ax_minimal(ax3)
    ax3.set_yscale("log")
    ax3.set_xlabel(r"$C_f$")
    ax3.set_ylabel(r"$N_{\mathrm{hit}}$")
    set_coupling_xticks(ax3, Cf_reg_arr)
    add_inner_legend(ax3, LEGEND_CFG_3)

    save_figure(
        fig3,
        REPRODUCED_FIGURE_DIR / "sample_size_at_accuracy_threshold_vs_final_coupling_no_backward_fep.png",
        show=False,
    )

    # ---------------- Plot 4: free-energy relative error ----------------

    fig4, axes4 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.78,
    )
    ax4 = axes4[0]

    ax4.plot(
        Cf_reg_arr,
        ERR_fwd_hit_reg,
        "o-",
        label="Forward FEP",
    )
    ax4.plot(
        Cf_reg_arr,
        ERR_red_minus_hit_reg,
        "s-",
        label=r"$\widehat{\Delta F^*_{\mathcal{S}}}^{(-)}$",
    )
    ax4.plot(
        Cf_reg_arr,
        ERR_red_plus_hit_reg,
        "^-",
        label=r"$\widehat{\Delta F^*_{\mathcal{S}}}^{(+)}$",
    )

    prl_ax_minimal(ax4)
    ax4.set_xlabel(r"$C_f$")
    ax4.set_ylabel(r"$\varepsilon_{\mathrm{rel}}$")
    set_coupling_xticks(ax4, Cf_reg_arr)
    add_inner_legend(ax4, LEGEND_CFG_4)

    save_figure(
        fig4,
        REPRODUCED_FIGURE_DIR / "free_energy_relative_error_vs_final_coupling_no_backward_fep.png",
        show=False,
    )

    # ---------------- Plot 5: recursive protocol ----------------

    fig5, axes5 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.68,
    )
    ax5 = axes5[0]

    ax5.plot(t_protocol, C_protocol, "-k")
    ax5.plot(t_protocol, C_protocol, "o", color="black", ms=3.0)

    prl_ax_minimal(ax5)
    ax5.set_xlabel(r"$t$")
    ax5.set_ylabel(r"$C(t)$")

    save_figure(
        fig5,
        REPRODUCED_FIGURE_DIR / "recursive_coupling_protocol.png",
        show=False,
    )

    # ---------------- Plot 6: divergence relative error ----------------

    fig6, axes6 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.78,
    )
    ax6 = axes6[0]

    ax6.plot(
        Cf_reg_arr,
        CHI_RELERR_reg,
        "o-",
        color="tab:purple",
        label="Divergence",
    )

    prl_ax_minimal(ax6)
    ax6.set_xlabel(r"$C_f$")
    ax6.set_ylabel(r"$\Delta \chi_{\mathrm{rel}}$")
    set_coupling_xticks(ax6, Cf_reg_arr)

    save_figure(
        fig6,
        REPRODUCED_FIGURE_DIR / "chi_squared_relative_error_vs_final_coupling.png",
        show=False,
    )


if __name__ == "__main__":
    main()