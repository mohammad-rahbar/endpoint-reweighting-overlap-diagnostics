# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


# -------------------------------
# Repository-relative paths
# -------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
GENERATED_FIGURE_DIR = ROOT / "figures" / "generated"

DATA_FILENAME = "single_step_endpoint_validation.npz"
DATA_PATH = DATA_DIR / DATA_FILENAME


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


def save_numerical_data(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    print(f"Saved data: {path}")


# -------------------------------
# Utilities
# -------------------------------

def mean_se(values: np.ndarray) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))

    if values.size > 1:
        se = float(np.std(values, ddof=1) / math.sqrt(values.size))
    else:
        se = 0.0

    return mean, se


@dataclass
class Params:
    beta: float
    lambda0: float
    omega: float
    mu: float
    dt: float
    t_ramp: float
    t_relax: float
    N_traj: int
    N_fep: int
    seed: int


# -------------------------------
# Potentials, HMF, environment functional
# -------------------------------

def U_S(x: np.ndarray, lam: float) -> np.ndarray:
    return 0.25 * (x * x - lam) ** 2


def dU_S_dx(x: np.ndarray, lam: float) -> np.ndarray:
    return (x * x - lam) * x


def U_E(y: np.ndarray, omega: float) -> np.ndarray:
    return 0.5 * omega * omega * y * y


def dU_E_dy(y: np.ndarray, omega: float) -> np.ndarray:
    return omega * omega * y


def V_SE(x: np.ndarray, y: np.ndarray, C: float) -> np.ndarray:
    return C * x * y


def dV_dx(x: np.ndarray, y: np.ndarray, C: float) -> np.ndarray:
    return C * y


def dV_dy(x: np.ndarray, y: np.ndarray, C: float) -> np.ndarray:
    return C * x


def Hstar_pos(
    x: np.ndarray,
    lam: float,
    C: float,
    omega: float,
) -> np.ndarray:
    return U_S(x, lam) - (C * C) * x * x / (2.0 * omega * omega)


def M_env(x: np.ndarray, C: float, p: Params) -> np.ndarray:
    exponent = p.beta * (C * C) * x * x / (
        2.0 * p.omega * p.omega
    )
    return np.exp(np.clip(exponent, -745.0, 700.0))


# -------------------------------
# Equilibrium integrals
# -------------------------------

def _adaptive_L_for_x(lam: float) -> float:
    return max(6.0, 2.5 + 1.5 * abs(lam))


def z_star(
    lam: float,
    C: float,
    p: Params,
    L: Optional[float] = None,
    npts: int = 20001,
) -> float:
    if L is None:
        L = _adaptive_L_for_x(lam)

    xs = np.linspace(-L, L, npts)
    vals = np.exp(
        np.clip(
            -p.beta * Hstar_pos(xs, lam, C, p.omega),
            -745.0,
            700.0,
        )
    )

    return float(np.trapezoid(vals, xs))


def one_plus_chi2_PfP0_C(
    lam: float,
    C0: float,
    Cf: float,
    p: Params,
    Z0_star: Optional[float] = None,
    Zf_star: Optional[float] = None,
    L: Optional[float] = None,
    npts: int = 20001,
) -> float:
    if L is None:
        L = _adaptive_L_for_x(lam)

    xs = np.linspace(-L, L, npts)

    if Z0_star is None:
        Z0_star = z_star(lam, C0, p, L=L, npts=npts)

    if Zf_star is None:
        Zf_star = z_star(lam, Cf, p, L=L, npts=npts)

    H0 = Hstar_pos(xs, lam, C0, p.omega)
    Hf = Hstar_pos(xs, lam, Cf, p.omega)

    integrand = (
        Z0_star / (Zf_star * Zf_star)
    ) * np.exp(
        np.clip(
            -p.beta * (2.0 * Hf - H0),
            -745.0,
            700.0,
        )
    )

    return float(np.trapezoid(integrand, xs))


def PS_density_x(
    x: np.ndarray,
    lam: float,
    C: float,
    p: Params,
    Zstar: Optional[float] = None,
) -> np.ndarray:
    if Zstar is None:
        Zstar = z_star(lam, C, p)

    H = Hstar_pos(x, lam, C, p.omega)
    return np.exp(-p.beta * H) / Zstar


# -------------------------------
# Initial canonical sampling at C = 0
# -------------------------------

def sample_x_from_US_MH(
    N: int,
    p: Params,
    lam: float,
    rng: np.random.Generator,
    n_burn: int = 2000,
) -> np.ndarray:
    def log_p_x(x: float) -> float:
        return -p.beta * U_S(x, lam)

    xs = np.empty(N, dtype=float)

    x = 0.0
    logp = log_p_x(x)
    proposal_sigma = 1.0

    for _ in range(n_burn):
        x_prop = x + rng.normal(scale=proposal_sigma)
        logp_prop = log_p_x(x_prop)

        if logp_prop - logp >= 0.0 or math.log(rng.random()) < logp_prop - logp:
            x = x_prop
            logp = logp_prop

    for i in range(N):
        x_prop = x + rng.normal(scale=proposal_sigma)
        logp_prop = log_p_x(x_prop)

        if logp_prop - logp >= 0.0 or math.log(rng.random()) < logp_prop - logp:
            x = x_prop
            logp = logp_prop

        xs[i] = x

    return xs


def sample_initial_canonical_C0(
    N: int,
    p: Params,
    lam0: float,
    C0: float,
    seed_offset: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    if abs(C0) >= 1e-12:
        raise ValueError("This sampler is defined only for C0 = 0.")

    rng = np.random.default_rng(p.seed + seed_offset)

    x0 = sample_x_from_US_MH(
        N=N,
        p=p,
        lam=lam0,
        rng=rng,
    )

    sigma_y = math.sqrt(
        1.0 / (p.beta * p.omega * p.omega)
    )

    y0 = rng.normal(scale=sigma_y, size=N)

    return x0, y0


# -------------------------------
# Overdamped Langevin dynamics
# -------------------------------

def linear_schedule(
    t: float,
    t_end: float,
    start: float,
    end: float,
) -> float:
    if t_end <= 0.0:
        return end

    s = min(max(t / t_end, 0.0), 1.0)
    return (1.0 - s) * start + s * end


def propagate_overdamped_Langevin(
    x0: np.ndarray,
    y0: np.ndarray,
    p: Params,
    C0: float,
    Cf: float,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(
        p.seed + 12345 + int(1000 * abs(Cf))
    )

    dt = p.dt
    n_steps_ramp = int(round(p.t_ramp / dt))
    n_steps_relax = int(round(p.t_relax / dt))
    n_steps = n_steps_ramp + n_steps_relax

    x = x0.copy()
    y = y0.copy()

    noise_scale = math.sqrt(
        2.0 * p.mu / p.beta * dt
    )

    t = 0.0

    for step in range(n_steps):
        if step < n_steps_ramp:
            Ct = linear_schedule(t, p.t_ramp, C0, Cf)
        else:
            Ct = Cf

        Fx = -(
            dU_S_dx(x, p.lambda0)
            + dV_dx(x, y, Ct)
        )

        Fy = -(
            dU_E_dy(y, p.omega)
            + dV_dy(x, y, Ct)
        )

        x += p.mu * Fx * dt + noise_scale * rng.normal(size=x.shape)
        y += p.mu * Fy * dt + noise_scale * rng.normal(size=y.shape)

        t += dt

    return x, y


# -------------------------------
# Forward Zwanzig FEP estimator
# -------------------------------

def zwanzig_fep_estimator(
    x0: np.ndarray,
    y0: np.ndarray,
    p: Params,
    Cf: float,
) -> Dict[str, float]:
    interaction_values = Cf * x0 * y0

    weights = np.exp(
        np.clip(
            -p.beta * interaction_values,
            -700.0,
            700.0,
        )
    )

    e_neg, se_neg = mean_se(weights)
    e_neg = max(e_neg, 1e-300)

    df_est = -(1.0 / p.beta) * math.log(e_neg)
    df_se = (1.0 / p.beta) * (se_neg / e_neg)

    sum_w = np.sum(weights)
    sum_w2 = np.sum(weights * weights)
    sample_count = float(weights.size)

    ess = (sum_w * sum_w) / max(sum_w2, 1e-300)
    ess_frac = ess / sample_count

    return {
        "e_neg": e_neg,
        "e_neg_se": se_neg,
        "df": df_est,
        "df_se": df_se,
        "ess": ess,
        "ess_frac": ess_frac,
    }


# -------------------------------
# Main
# -------------------------------

def main():
    prl_style()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    GENERATED_FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    p = Params(
        beta=1.0,
        lambda0=4.0,
        omega=1.0,
        mu=1.0,
        dt=1e-2,
        t_ramp=10.0,
        t_relax=10.0,
        N_traj=40000,
        N_fep=40000,
        seed=123,
    )

    C0 = 0.0

    C_final_regular = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        dtype=float,
    )

    C_selected = np.array(
        [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        dtype=float,
    )

    Z0_star = z_star(p.lambda0, C0, p)

    DF_exact_reg = []
    DF_traj_minus_reg = []
    DF_traj_plus_reg = []
    DF_fep_reg = []

    FEP_df_se_reg = []
    FEP_ess_reg = []
    FEP_ess_fraction_reg = []

    Z_star_Cf = []
    one_plus_chi2_reg = []

    for idx, Cf in enumerate(C_final_regular):
        print(f"\n[Regular] C_f = {Cf:.3f}")

        Zf_star = z_star(p.lambda0, Cf, p)
        Z_star_Cf.append(Zf_star)

        e_neg_exact = max(Zf_star / Z0_star, 1e-300)
        df_exact = -(1.0 / p.beta) * math.log(e_neg_exact)

        one_plus_chi2 = one_plus_chi2_PfP0_C(
            lam=p.lambda0,
            C0=C0,
            Cf=Cf,
            p=p,
            Z0_star=Z0_star,
            Zf_star=Zf_star,
        )

        x0_traj, y0_traj = sample_initial_canonical_C0(
            N=p.N_traj,
            p=p,
            lam0=p.lambda0,
            C0=C0,
            seed_offset=1000 + idx,
        )

        x0_fep, y0_fep = sample_initial_canonical_C0(
            N=p.N_fep,
            p=p,
            lam0=p.lambda0,
            C0=C0,
            seed_offset=2000 + idx,
        )

        fep_result = zwanzig_fep_estimator(
            x0=x0_fep,
            y0=y0_fep,
            p=p,
            Cf=Cf,
        )

        x_eq, y_eq = propagate_overdamped_Langevin(
            x0=x0_traj,
            y0=y0_traj,
            p=p,
            C0=C0,
            Cf=Cf,
        )

        M_vals = M_env(x_eq, Cf, p)
        M_vals_inv = 1.0 / M_vals

        e_neg_traj, _ = mean_se(M_vals)
        e_pos_traj, _ = mean_se(M_vals_inv)

        e_neg_traj = max(e_neg_traj, 1e-300)
        e_pos_traj = max(e_pos_traj, 1e-300)

        df_traj_minus = -(1.0 / p.beta) * math.log(
            e_neg_traj / max(one_plus_chi2, 1e-300)
        )

        df_traj_plus = +(1.0 / p.beta) * math.log(e_pos_traj)

        print(f"  FEP ΔF ≈ {fep_result['df']:.4f} (ESS/N ≈ {fep_result['ess_frac']:.3f})")
        print(f"  Exact ΔF*       = {df_exact:.4f}")
        print(f"  Traj (minus)    = {df_traj_minus:.4f}")
        print(f"  Traj (plus)     = {df_traj_plus:.4f}")

        DF_exact_reg.append(df_exact)
        DF_traj_minus_reg.append(df_traj_minus)
        DF_traj_plus_reg.append(df_traj_plus)
        DF_fep_reg.append(fep_result["df"])

        FEP_df_se_reg.append(fep_result["df_se"])
        FEP_ess_reg.append(fep_result["ess"])
        FEP_ess_fraction_reg.append(fep_result["ess_frac"])

        one_plus_chi2_reg.append(one_plus_chi2)

    x_grid = np.linspace(-6.0, 6.0, 1000)

    P0 = PS_density_x(
        x_grid,
        p.lambda0,
        C0,
        p,
        Zstar=Z0_star,
    )

    PS_density_reg = np.empty(
        (len(C_final_regular), len(x_grid)),
        dtype=float,
    )

    for i, Cf in enumerate(C_final_regular):
        PS_density_reg[i, :] = PS_density_x(
            x_grid,
            p.lambda0,
            Cf,
            p,
            Zstar=Z_star_Cf[i],
        )

    t_ramp_grid = np.arange(
        0.0,
        p.t_ramp + 1e-12,
        p.dt,
    )

    t_relax_grid = np.arange(
        p.dt,
        p.t_relax + 1e-12,
        p.dt,
    )

    t_protocol = np.concatenate(
        [t_ramp_grid, p.t_ramp + t_relax_grid]
    )

    C_protocols = np.empty(
        (len(C_final_regular), len(t_protocol)),
        dtype=float,
    )

    for i, Cf in enumerate(C_final_regular):
        C_ramp = np.array([
            linear_schedule(tt, p.t_ramp, C0, Cf)
            for tt in t_ramp_grid
        ])

        C_relax = np.full_like(
            t_relax_grid,
            Cf,
            dtype=float,
        )

        C_protocols[i, :] = np.concatenate(
            [C_ramp, C_relax]
        )

    save_numerical_data(
        DATA_PATH,
        C0=np.array([C0], dtype=float),
        C_final_regular=C_final_regular,
        C_selected=C_selected,
        Z0_star=np.array([Z0_star], dtype=float),
        Z_star_Cf=np.array(Z_star_Cf, dtype=float),
        one_plus_chi2_reg=np.array(one_plus_chi2_reg, dtype=float),
        DF_exact_reg=np.array(DF_exact_reg, dtype=float),
        DF_fep_reg=np.array(DF_fep_reg, dtype=float),
        DF_traj_minus_reg=np.array(DF_traj_minus_reg, dtype=float),
        DF_traj_plus_reg=np.array(DF_traj_plus_reg, dtype=float),
        FEP_df_se_reg=np.array(FEP_df_se_reg, dtype=float),
        FEP_ess_reg=np.array(FEP_ess_reg, dtype=float),
        FEP_ess_fraction_reg=np.array(FEP_ess_fraction_reg, dtype=float),
        x_grid=x_grid,
        P0=P0,
        PS_density_reg=PS_density_reg,
        t_protocol=t_protocol,
        C_protocols=C_protocols,
        beta=np.array([p.beta], dtype=float),
        lambda0=np.array([p.lambda0], dtype=float),
        omega=np.array([p.omega], dtype=float),
        mu=np.array([p.mu], dtype=float),
        dt=np.array([p.dt], dtype=float),
        t_ramp=np.array([p.t_ramp], dtype=float),
        t_relax=np.array([p.t_relax], dtype=float),
        N_traj=np.array([p.N_traj], dtype=int),
        N_fep=np.array([p.N_fep], dtype=int),
        seed=np.array([p.seed], dtype=int),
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

    cmap = plt.get_cmap("turbo")
    norm = mpl.colors.Normalize(
        vmin=C_final_regular.min(),
        vmax=C_final_regular.max(),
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
        GENERATED_FIGURE_DIR / "free_energy_vs_final_coupling.png",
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
        GENERATED_FIGURE_DIR / "system_marginal_overlap_all_couplings.png",
        show=False,
    )

    # -------------------------------
    # Plot: shaded marginal overlaps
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
            GENERATED_FIGURE_DIR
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
        p.t_ramp,
        color="0.6",
        linewidth=0.8,
        linestyle="--",
    )

    ax3.set_xlim(-1.0, p.t_ramp + p.t_relax)

    prl_ax_minimal(ax3)
    ax3.set_xlabel("")
    ax3.set_ylabel("")

    save_figure(
        fig3,
        GENERATED_FIGURE_DIR / "coupling_protocols.png",
        show=False,
    )


if __name__ == "__main__":
    main()