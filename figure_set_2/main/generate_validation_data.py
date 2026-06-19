# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Tuple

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

DATA_FILENAME = "multi_n_endpoint_validation.npz"
DATA_PATH = DATA_DIR / DATA_FILENAME

BASE_RANDOM_SEED = 1000000
METROPOLIS_BURNIN = 3000
METROPOLIS_THIN = 10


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
# Parameters and bookkeeping
# -------------------------------

@dataclass
class Params:
    beta: float
    lambda0: float
    omega: float
    mu: float
    t_ramp: float
    t_eq: float
    dt: float


# -------------------------------
# Per-plot legend controls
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

LEGEND_CFG_4 = {
    "loc": "upper left",
    "bbox_to_anchor": (0.10, 0.98),
    "fontsize": 6.6,
    "handlelength": 1.4,
    "borderpad": 0.25,
    "labelspacing": 0.18,
    "handletextpad": 0.35,
    "borderaxespad": 0.18,
    "title_fontsize": 6.6,
}


# -------------------------------
# Model
# -------------------------------

def U_S(x: np.ndarray, lam: float) -> np.ndarray:
    return 0.25 * (x * x - lam) ** 2


def dU_S_dx(x: np.ndarray, lam: float) -> np.ndarray:
    return x * (x * x - lam)


def Hstar_pos(x: np.ndarray, lam: float, C: float, omega: float) -> np.ndarray:
    return U_S(x, lam) - (C * C) * x * x / (2.0 * omega * omega)


def reduced_u(x: np.ndarray, lam: float, C: float, p: Params) -> np.ndarray:
    return p.beta * Hstar_pos(x, lam, C, p.omega)


def M_ratio_env(x: np.ndarray, Ci: float, Cf: float, p: Params) -> np.ndarray:
    dc2 = Cf * Cf - Ci * Ci
    expo = p.beta * dc2 * x * x / (2.0 * p.omega * p.omega)
    return np.exp(np.clip(expo, -745.0, 700.0))


def U_tot_xy(
    x: np.ndarray,
    y: np.ndarray,
    lam: float,
    C: float,
    omega: float,
) -> np.ndarray:
    return U_S(x, lam) + 0.5 * omega * omega * y * y + C * x * y


def composite_u(
    x: np.ndarray,
    y: np.ndarray,
    lam: float,
    C: float,
    p: Params,
) -> np.ndarray:
    return p.beta * U_tot_xy(x, y, lam, C, p.omega)


def dU_tot_dx(x: np.ndarray, y: np.ndarray, lam: float, C: float) -> np.ndarray:
    return dU_S_dx(x, lam) + C * y


def dU_tot_dy(x: np.ndarray, y: np.ndarray, omega: float, C: float) -> np.ndarray:
    return omega * omega * y + C * x


# -------------------------------
# Low-level quadrature
# -------------------------------

def _adaptive_L_for_x(lam: float) -> float:
    return max(8.0, 2.5 + 1.8 * abs(lam))


def _refine_n(n: int) -> int:
    return 2 * n - 1


def converged(a: float, b: float, tol: float) -> bool:
    scale = max(1.0, abs(a), abs(b))
    return abs(a - b) <= tol * scale


def integrate_1d_converged(
    func: Callable[[np.ndarray], np.ndarray],
    L0: float,
    tol: float = 1e-9,
    n0: int = 801,
    max_refine: int = 8,
    max_expand: int = 6,
    expand_factor: float = 1.5,
) -> Tuple[float, float, int]:
    if n0 % 2 == 0:
        n0 += 1

    L = L0
    prev_domain_val = None

    for _ in range(max_expand):
        n = n0
        xs = np.linspace(-L, L, n)
        vals = func(xs)
        I_prev = float(np.trapezoid(vals, xs))

        refined_ok = False

        for _ in range(max_refine):
            n_new = _refine_n(n)
            xs_new = np.linspace(-L, L, n_new)
            vals_new = func(xs_new)
            I_new = float(np.trapezoid(vals_new, xs_new))

            if converged(I_prev, I_new, tol):
                I_refined = I_new
                refined_ok = True
                n = n_new
                break

            n = n_new
            I_prev = I_new

        if not refined_ok:
            I_refined = I_prev

        if prev_domain_val is not None and converged(prev_domain_val, I_refined, tol):
            return I_refined, L, n

        prev_domain_val = I_refined
        L *= expand_factor

    return prev_domain_val, L / expand_factor, n


def z_star_conv(lam: float, C: float, p: Params, tol: float) -> float:
    L0 = _adaptive_L_for_x(lam)

    def f(xs: np.ndarray) -> np.ndarray:
        return np.exp(
            np.clip(
                -p.beta * Hstar_pos(xs, lam, C, p.omega),
                -745.0,
                700.0,
            )
        )

    val, _, _ = integrate_1d_converged(f, L0=L0, tol=tol)
    return float(val)


def one_plus_chi2_exact_conv(
    lam: float,
    Ci: float,
    Cf: float,
    p: Params,
    tol: float,
) -> float:
    Zi = z_star_conv(lam, Ci, p, tol=tol)
    Zf = z_star_conv(lam, Cf, p, tol=tol)

    L0 = _adaptive_L_for_x(lam)

    def integrand(xs: np.ndarray) -> np.ndarray:
        Hi = Hstar_pos(xs, lam, Ci, p.omega)
        Hf = Hstar_pos(xs, lam, Cf, p.omega)
        expo = -p.beta * (2.0 * Hf - Hi)
        return np.exp(np.clip(expo, -745.0, 700.0))

    integral_val, _, _ = integrate_1d_converged(
        integrand,
        L0=L0,
        tol=tol,
    )

    out = (Zi / max(Zf * Zf, 1e-300)) * integral_val
    return max(float(out), 1e-300)


# -------------------------------
# Samplers
# -------------------------------

def log_prob_composite_xy(
    x: float,
    y: float,
    lam: float,
    C: float,
    p: Params,
) -> float:
    return -float(
        composite_u(
            np.array([x]),
            np.array([y]),
            lam,
            C,
            p,
        )[0]
    )


def metropolis_2d_composite_samples(
    n_samples: int,
    lam: float,
    C: float,
    p: Params,
    rng: np.random.Generator,
    proposal_sigma_x: float = 1.0,
    proposal_sigma_y: float = 1.0,
    burnin: int = METROPOLIS_BURNIN,
    thin: int = METROPOLIS_THIN,
    x_init: float = 0.0,
    y_init: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.empty(n_samples, dtype=float)
    ys = np.empty(n_samples, dtype=float)

    x = float(x_init)
    y = float(y_init)
    logp_xy = log_prob_composite_xy(x, y, lam, C, p)

    total_steps = burnin + n_samples * thin
    kept = 0

    for step in range(total_steps):
        x_prop = x + proposal_sigma_x * rng.normal()
        y_prop = y + proposal_sigma_y * rng.normal()

        logp_prop = log_prob_composite_xy(x_prop, y_prop, lam, C, p)
        log_alpha = logp_prop - logp_xy

        if log_alpha >= 0.0 or math.log(rng.random()) < log_alpha:
            x = x_prop
            y = y_prop
            logp_xy = logp_prop

        if step >= burnin and ((step - burnin + 1) % thin == 0):
            xs[kept] = x
            ys[kept] = y
            kept += 1

    return xs, ys


def sample_composite_equilibrium(
    n_samples: int,
    lam: float,
    C: float,
    p: Params,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    sigma_x = 1.1 + 0.18 * abs(lam) ** 0.5 + 0.20 * abs(C)
    sigma_y = 1.0 / math.sqrt(max(p.beta * p.omega * p.omega, 1e-12))

    return metropolis_2d_composite_samples(
        n_samples=n_samples,
        lam=lam,
        C=C,
        p=p,
        rng=rng,
        proposal_sigma_x=sigma_x,
        proposal_sigma_y=sigma_y,
        burnin=METROPOLIS_BURNIN,
        thin=METROPOLIS_THIN,
        x_init=0.0,
        y_init=0.0,
    )


def sample_initial_conditions_uncoupled(
    n_samples: int,
    p: Params,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    return sample_composite_equilibrium(
        n_samples=n_samples,
        lam=p.lambda0,
        C=0.0,
        p=p,
        rng=rng,
    )


# -------------------------------
# One-step dynamic protocol
# -------------------------------

def C_protocol_onestep(t: float, Cf: float, p: Params) -> float:
    if p.t_ramp <= 0.0:
        return Cf

    if t <= p.t_ramp:
        return Cf * (t / p.t_ramp)

    return Cf


def propagate_overdamped_langevin_onestep(
    x0: np.ndarray,
    y0: np.ndarray,
    Cf: float,
    p: Params,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    x = np.array(x0, dtype=float, copy=True)
    y = np.array(y0, dtype=float, copy=True)

    ntraj = x.size
    nsteps = int(round(p.t_eq / p.dt))
    noise_scale = math.sqrt(2.0 * p.mu / p.beta * p.dt)

    for k in range(nsteps):
        t = k * p.dt
        Ck = C_protocol_onestep(t, Cf, p)

        fx = -p.mu * dU_tot_dx(x, y, p.lambda0, Ck)
        fy = -p.mu * dU_tot_dy(x, y, p.omega, Ck)

        x += fx * p.dt + noise_scale * rng.normal(size=ntraj)
        y += fy * p.dt + noise_scale * rng.normal(size=ntraj)

    return x, y


def one_step_protocol_series(Cf: float, p: Params) -> Tuple[np.ndarray, np.ndarray]:
    t_vals = np.array([0.0, p.t_ramp, p.t_eq], dtype=float)
    c_vals = np.array([0.0, Cf, Cf], dtype=float)
    return t_vals, c_vals


# -------------------------------
# Estimators
# -------------------------------

def evaluate_fwd(
    Cf: float,
    p: Params,
    n_samples: int,
    rng: np.random.Generator,
) -> Dict[str, float]:
    rng_init = np.random.default_rng(rng.integers(0, 2**32 - 1))

    x0, y0 = sample_initial_conditions_uncoupled(
        n_samples=n_samples,
        p=p,
        rng=rng_init,
    )

    du_fwd = (
        composite_u(x0, y0, p.lambda0, Cf, p)
        - composite_u(x0, y0, p.lambda0, 0.0, p)
    )

    avg_exp_fwd = max(
        float(np.mean(np.exp(np.clip(-du_fwd, -700.0, 700.0)))),
        1e-300,
    )

    df_fwd = -(1.0 / p.beta) * math.log(avg_exp_fwd)
    return {"est": df_fwd}


def evaluate_bwd(
    Cf: float,
    p: Params,
    n_samples: int,
    rng: np.random.Generator,
) -> Dict[str, float]:
    rng_final = np.random.default_rng(rng.integers(0, 2**32 - 1))

    xf_eq, yf_eq = sample_composite_equilibrium(
        n_samples=n_samples,
        lam=p.lambda0,
        C=Cf,
        p=p,
        rng=rng_final,
    )

    du_bwd = (
        composite_u(xf_eq, yf_eq, p.lambda0, 0.0, p)
        - composite_u(xf_eq, yf_eq, p.lambda0, Cf, p)
    )

    avg_exp_bwd = max(
        float(np.mean(np.exp(np.clip(-du_bwd, -700.0, 700.0)))),
        1e-300,
    )

    df_bwd = +(1.0 / p.beta) * math.log(avg_exp_bwd)
    return {"est": df_bwd}


def evaluate_reduced(
    Cf: float,
    p: Params,
    n_samples: int,
    rng: np.random.Generator,
) -> Dict[str, float]:
    rng_init = np.random.default_rng(rng.integers(0, 2**32 - 1))
    rng_dyn = np.random.default_rng(rng.integers(0, 2**32 - 1))

    x0, y0 = sample_initial_conditions_uncoupled(
        n_samples=n_samples,
        p=p,
        rng=rng_init,
    )

    xf, yf = propagate_overdamped_langevin_onestep(
        x0=x0,
        y0=y0,
        Cf=Cf,
        p=p,
        rng=rng_dyn,
    )

    M_final = np.maximum(M_ratio_env(xf, 0.0, Cf, p), 1e-300)

    avg_M = max(float(np.mean(M_final)), 1e-300)
    avg_Minv = max(float(np.mean(1.0 / M_final)), 1e-300)
    one_plus_chi2 = max(avg_M * avg_Minv, 1e-300)

    df_red_minus = -(1.0 / p.beta) * math.log(avg_M / one_plus_chi2)
    df_red_plus = +(1.0 / p.beta) * math.log(avg_Minv)
    log_one_plus_chi2 = math.log(one_plus_chi2)

    return {
        "est_minus": df_red_minus,
        "est_plus": df_red_plus,
        "chi": log_one_plus_chi2,
    }


# -------------------------------
# Error metrics
# -------------------------------

def absolute_relative_error(
    est: float,
    exact: float,
    zero_tol: float = 1e-14,
) -> float:
    if abs(exact) > zero_tol:
        return abs(est - exact) / abs(exact)

    return abs(est - exact)


def mean_and_sem(
    arr: np.ndarray,
    axis: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(arr, axis=axis)

    if arr.shape[axis] > 1:
        std = np.nanstd(arr, axis=axis, ddof=1)
        sem = std / math.sqrt(arr.shape[axis])
    else:
        sem = np.zeros_like(mean)

    return mean, sem


def error_from_mean_curve(
    mean_curve: np.ndarray,
    exact_curve: np.ndarray,
) -> np.ndarray:
    out = np.zeros_like(mean_curve, dtype=float)

    for j in range(mean_curve.size):
        out[j] = absolute_relative_error(
            float(mean_curve[j]),
            float(exact_curve[j]),
        )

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
            label="Eq.",
        ),
        Line2D(
            [0],
            [0],
            color=estimator_colors["redp"],
            linestyle="-",
            marker=None,
            label="Eq.",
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
            label="Eq.",
        ),
        Line2D(
            [0],
            [0],
            color=estimator_colors["redp"],
            linestyle="-",
            marker=None,
            label="Eq.",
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


# -------------------------------
# Save numerical data
# -------------------------------

def save_numerical_data(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    print(f"Saved data: {path}")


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
        t_ramp=1.0,
        t_eq=5.0,
        dt=1e-2,
    )

    quad_tol = 1e-4
    n_rep = 10
    sample_schedule = [100, 1000, 10000, 100000]
    C_vals = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        dtype=float,
    )

    n_targets = len(C_vals)
    S = len(sample_schedule)

    Z0 = z_star_conv(p.lambda0, 0.0, p, tol=quad_tol)

    Z_star_vals = np.array(
        [
            z_star_conv(
                p.lambda0,
                float(C),
                p,
                tol=quad_tol,
            )
            for C in C_vals
        ],
        dtype=float,
    )

    DF_exact_all = np.zeros_like(C_vals, dtype=float)
    LOG_CHI2_EXACT_all = np.zeros_like(C_vals, dtype=float)

    for j, Cf in enumerate(C_vals):
        Zf = Z_star_vals[j]

        DF_exact_all[j] = -(1.0 / p.beta) * math.log(
            max(Zf / Z0, 1e-300)
        )

        one_plus_chi2_exact = one_plus_chi2_exact_conv(
            lam=p.lambda0,
            Ci=0.0,
            Cf=float(Cf),
            p=p,
            tol=quad_tol,
        )

        LOG_CHI2_EXACT_all[j] = math.log(
            max(one_plus_chi2_exact, 1e-300)
        )

    FWD_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)
    BWD_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)
    REDM_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)
    REDP_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)
    CHI_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)

    print("\n=== MULTI-N / REFERENCE-STYLE VERSION ===")
    print(f"sample schedule = {sample_schedule}")
    print(f"C targets       = {C_vals}")
    print("=========================================\n")

    for iN, N in enumerate(sample_schedule):
        print(f"[BUILD] N = {N}")

        for rep in range(n_rep):
            rng = np.random.default_rng(
                BASE_RANDOM_SEED + 10000 * iN + rep
            )

            for j, Cf in enumerate(C_vals):
                rng_fwd = np.random.default_rng(
                    rng.integers(0, 2**32 - 1)
                )
                rng_bwd = np.random.default_rng(
                    rng.integers(0, 2**32 - 1)
                )
                rng_red = np.random.default_rng(
                    rng.integers(0, 2**32 - 1)
                )

                out_fwd = evaluate_fwd(
                    float(Cf),
                    p,
                    N,
                    rng_fwd,
                )
                out_bwd = evaluate_bwd(
                    float(Cf),
                    p,
                    N,
                    rng_bwd,
                )
                out_red = evaluate_reduced(
                    float(Cf),
                    p,
                    N,
                    rng_red,
                )

                FWD_store[iN, rep, j] = out_fwd["est"]
                BWD_store[iN, rep, j] = out_bwd["est"]
                REDM_store[iN, rep, j] = out_red["est_minus"]
                REDP_store[iN, rep, j] = out_red["est_plus"]
                CHI_store[iN, rep, j] = out_red["chi"]

    FWD_mean, FWD_sem = mean_and_sem(FWD_store, axis=1)
    BWD_mean, BWD_sem = mean_and_sem(BWD_store, axis=1)
    REDM_mean, REDM_sem = mean_and_sem(REDM_store, axis=1)
    REDP_mean, REDP_sem = mean_and_sem(REDP_store, axis=1)
    CHI_mean, CHI_sem = mean_and_sem(CHI_store, axis=1)

    ERR_FWD = np.array(
        [
            error_from_mean_curve(FWD_mean[iN], DF_exact_all)
            for iN in range(S)
        ]
    )
    ERR_BWD = np.array(
        [
            error_from_mean_curve(BWD_mean[iN], DF_exact_all)
            for iN in range(S)
        ]
    )
    ERR_REDM = np.array(
        [
            error_from_mean_curve(REDM_mean[iN], DF_exact_all)
            for iN in range(S)
        ]
    )
    ERR_REDP = np.array(
        [
            error_from_mean_curve(REDP_mean[iN], DF_exact_all)
            for iN in range(S)
        ]
    )

    estimator_colors = {
        "fwd": "tab:blue",
        "bwd": "tab:orange",
        "redm": "tab:green",
        "redp": "tab:red",
    }

    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    linestyles = ["-", "--", "-.", ":"]

    est_handles = estimator_handles(estimator_colors)
    err_est_handles = error_estimator_handles(estimator_colors)
    n_handles = sample_handles(sample_schedule, markers, linestyles)

    save_numerical_data(
        DATA_PATH,
        C_vals=C_vals,
        sample_schedule=np.array(sample_schedule, dtype=int),
        markers=np.array(markers, dtype="<U8"),
        linestyles=np.array(linestyles, dtype="<U8"),
        DF_exact_all=DF_exact_all,
        LOG_CHI2_EXACT_all=LOG_CHI2_EXACT_all,
        FWD_store=FWD_store,
        BWD_store=BWD_store,
        REDM_store=REDM_store,
        REDP_store=REDP_store,
        CHI_store=CHI_store,
        FWD_mean=FWD_mean,
        BWD_mean=BWD_mean,
        REDM_mean=REDM_mean,
        REDP_mean=REDP_mean,
        CHI_mean=CHI_mean,
        FWD_sem=FWD_sem,
        BWD_sem=BWD_sem,
        REDM_sem=REDM_sem,
        REDP_sem=REDP_sem,
        CHI_sem=CHI_sem,
        ERR_FWD=ERR_FWD,
        ERR_BWD=ERR_BWD,
        ERR_REDM=ERR_REDM,
        ERR_REDP=ERR_REDP,
        Z0=np.array([Z0], dtype=float),
        Z_star_vals=Z_star_vals,
        beta=np.array([p.beta], dtype=float),
        lambda0=np.array([p.lambda0], dtype=float),
        omega=np.array([p.omega], dtype=float),
        mu=np.array([p.mu], dtype=float),
        t_ramp=np.array([p.t_ramp], dtype=float),
        t_eq=np.array([p.t_eq], dtype=float),
        dt=np.array([p.dt], dtype=float),
        quad_tol=np.array([quad_tol], dtype=float),
        n_rep=np.array([n_rep], dtype=int),
        base_random_seed=np.array([BASE_RANDOM_SEED], dtype=int),
        metropolis_burnin=np.array([METROPOLIS_BURNIN], dtype=int),
        metropolis_thin=np.array([METROPOLIS_THIN], dtype=int),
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
        GENERATED_FIGURE_DIR / "free_energy_vs_final_coupling.png",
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
        GENERATED_FIGURE_DIR / "chi_squared_divergence_vs_final_coupling.png",
        show=False,
    )

    # ---------------- Plot 3: error curves ----------------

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
        GENERATED_FIGURE_DIR / "free_energy_relative_error_vs_final_coupling.png",
        show=False,
    )

    # ---------------- Plot 4: mean error vs N ----------------

    fig4, axes4 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.78,
    )
    ax4 = axes4[0]

    N_const = np.array(sample_schedule, dtype=float)

    fwd_mean_error_per_N = np.array(
        [np.mean(ERR_FWD[iN, 1:]) for iN in range(S)]
    )
    bwd_mean_error_per_N = np.array(
        [np.mean(ERR_BWD[iN, 1:]) for iN in range(S)]
    )
    redm_mean_error_per_N = np.array(
        [np.mean(ERR_REDM[iN, 1:]) for iN in range(S)]
    )
    redp_mean_error_per_N = np.array(
        [np.mean(ERR_REDP[iN, 1:]) for iN in range(S)]
    )

    ax4.plot(
        N_const,
        fwd_mean_error_per_N,
        "o-",
        color=estimator_colors["fwd"],
        label="Forward FEP",
    )
    ax4.plot(
        N_const,
        bwd_mean_error_per_N,
        "v-",
        color=estimator_colors["bwd"],
        label="Backward FEP",
    )
    ax4.plot(
        N_const,
        redm_mean_error_per_N,
        "s-",
        color=estimator_colors["redm"],
        label="Eq.",
    )
    ax4.plot(
        N_const,
        redp_mean_error_per_N,
        "^-",
        color=estimator_colors["redp"],
        label="Eq.",
    )

    prl_ax_minimal(ax4)
    ax4.set_xscale("log")
    ax4.set_yscale("log")
    ax4.set_xlabel(r"$N$")
    ax4.set_ylabel(r"$\langle \varepsilon_{\mathrm{rel}} \rangle$")

    add_inner_legend(
        ax4,
        handles=err_est_handles,
        cfg=LEGEND_CFG_4,
        title="Estimator",
    )

    save_figure(
        fig4,
        GENERATED_FIGURE_DIR / "mean_relative_error_vs_sample_size.png",
        show=False,
    )

    # ---------------- Plot 5: one-step protocol ----------------

    fig5, axes5 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.68,
    )
    ax5 = axes5[0]

    Cf_protocol = float(C_vals[-1])
    t_protocol, C_protocol = one_step_protocol_series(
        Cf_protocol,
        p,
    )

    ax5.plot(t_protocol, C_protocol, "-k")
    ax5.plot(t_protocol, C_protocol, "o", color="black", ms=3.0)

    prl_ax_minimal(ax5)
    ax5.set_xlabel(r"$t$")
    ax5.set_ylabel(r"$C(t)$")

    save_figure(
        fig5,
        GENERATED_FIGURE_DIR / "one_step_coupling_protocol.png",
        show=False,
    )


if __name__ == "__main__":
    main()