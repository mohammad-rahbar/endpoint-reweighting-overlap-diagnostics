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

DATA_FILENAME = "single_step_endpoint_validation.npz"
DATA_FILE = DATA_DIR / DATA_FILENAME


# -------------------------------
# PRL-style plotting helpers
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
        "mathtext.default": "regular",
        "legend.frameon": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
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


def save_figure(fig, path: Path, show: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout(pad=1.0)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved figure: {path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    prl_style()

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "The required data archive was not found:\n"
            f"  {DATA_FILE}\n\n"
            "Run the generation script first:\n"
            "  python figure_set_1/main/generate_validation_data.py"
        )

    REPRODUCED_FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(DATA_FILE, allow_pickle=False) as data:
        C_final_regular = data["C_final_regular"]
        C_selected = data["C_selected"]

        DF_exact_reg = data["DF_exact_reg"]
        DF_fep_reg = data["DF_fep_reg"]
        DF_traj_minus_reg = data["DF_traj_minus_reg"]

        x_grid = data["x_grid"]
        P0 = data["P0"]
        PS_density_reg = data["PS_density_reg"]

        t_protocol = data["t_protocol"]
        C_protocols = data["C_protocols"]

        t_ramp = float(data["t_ramp"][0])
        t_relax = float(data["t_relax"][0])

    cmap = plt.get_cmap("turbo")
    norm = mpl.colors.Normalize(
        vmin=C_final_regular.min(),
        vmax=C_final_regular.max(),
    )

    # -------------------------------
    # Plot: free energy versus C_f
    # -------------------------------

    fig1, axes1 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.7,
    )
    ax1 = axes1[0]

    ax1.plot(
        C_final_regular,
        DF_exact_reg,
        "-k",
    )

    for i, Cf in enumerate(C_final_regular):
        color = cmap(norm(Cf))

        ax1.plot(
            [Cf],
            [DF_fep_reg[i]],
            marker="o",
            linestyle="None",
            color=color,
            mfc=color,
            mec=color,
            zorder=3,
        )

        ax1.plot(
            [Cf],
            [DF_traj_minus_reg[i]],
            marker="s",
            linestyle="None",
            color=color,
            mfc=color,
            mec=color,
            zorder=3,
        )

    shape_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            color="black",
            label="FEP",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="None",
            color="black",
            label="Eq.",
        ),
        Line2D(
            [0],
            [0],
            linestyle="-",
            color="black",
            label="Exact",
        ),
    ]

    ax1.legend(
        handles=shape_handles,
        loc="lower left",
        frameon=False,
    )

    prl_ax_minimal(ax1)
    ax1.set_xlabel("")
    ax1.set_ylabel("")

    save_figure(
        fig1,
        REPRODUCED_FIGURE_DIR / "free_energy_vs_final_coupling.png",
        show=False,
    )

    # -------------------------------
    # Plot: all system marginals
    # -------------------------------

    fig2, axes2 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.7,
    )
    ax2 = axes2[0]

    for i, Cf in enumerate(C_final_regular):
        ax2.plot(
            x_grid,
            PS_density_reg[i, :],
            color=cmap(norm(Cf)),
        )

    prl_ax_minimal(ax2)
    ax2.set_xlabel("")
    ax2.set_ylabel("")

    save_figure(
        fig2,
        REPRODUCED_FIGURE_DIR / "system_marginal_overlap_all_couplings.png",
        show=False,
    )

    # -------------------------------
    # Plot: shaded overlaps
    # -------------------------------

    for Cf in C_selected:
        index = int(np.where(np.isclose(C_final_regular, Cf))[0][0])

        Pf = PS_density_reg[index, :]
        overlap = np.minimum(P0, Pf)
        color = cmap(norm(Cf))

        fig_overlap, axes_overlap = prl_figure(
            ncols=1,
            nrows=1,
            width_pt=246.0,
            hratio=0.7,
        )
        ax_overlap = axes_overlap[0]

        ax_overlap.plot(
            x_grid,
            P0,
            "-",
            color="black",
            linewidth=3.0,
        )

        ax_overlap.plot(
            x_grid,
            Pf,
            "-",
            color=color,
            linewidth=3.0,
        )

        ax_overlap.fill_between(
            x_grid,
            overlap,
            0.0,
            where=(overlap > 0.0),
            facecolor=color,
            alpha=0.9,
            linewidth=0.0,
        )

        prl_ax_minimal(ax_overlap)
        ax_overlap.set_xlabel("")
        ax_overlap.set_ylabel("")

        Cf_tag = str(Cf).replace(".", "p")

        save_figure(
            fig_overlap,
            REPRODUCED_FIGURE_DIR
            / f"system_marginal_overlap_shaded_Cf_{Cf_tag}.png",
            show=False,
        )

    # -------------------------------
    # Plot: coupling protocols
    # -------------------------------

    fig3, axes3 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.6,
    )
    ax3 = axes3[0]

    for i, Cf in enumerate(C_final_regular):
        ax3.plot(
            t_protocol,
            C_protocols[i, :],
            "-",
            linewidth=1.3,
            color=cmap(norm(Cf)),
        )

    ax3.axvline(
        t_ramp,
        color="0.6",
        linewidth=0.8,
        linestyle="--",
    )

    ax3.set_xlim(-1.0, t_ramp + t_relax)

    prl_ax_minimal(ax3)
    ax3.set_xlabel("")
    ax3.set_ylabel("")

    save_figure(
        fig3,
        REPRODUCED_FIGURE_DIR / "coupling_protocols.png",
        show=False,
    )


if __name__ == "__main__":
    main()