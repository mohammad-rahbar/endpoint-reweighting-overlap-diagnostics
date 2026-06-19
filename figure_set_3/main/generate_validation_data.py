# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


# -------------------------------
# Repository-relative paths
# -------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
GENERATED_FIGURE_DIR = ROOT / "figures" / "generated"

DATA_FILENAME = "recursive_endpoint_validation.npz"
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


def save_numerical_data(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    print(f"Saved data: {path}")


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


@dataclass
class ThresholdResult:
    estimate_at_hit: float
    metric_at_hit: float
    n_hit: int
    i_hit: int
    reached: bool


# -------------------------------
# Per-plot legend controls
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
# Model
# -------------------------------

def U_S(x: np.ndarray, lam: float) -> np.ndarray:
    return 0.25 * (x * x - lam) ** 2


def dU_S_dx(x: np.ndarray, lam: float) -> np.ndarray:
    return x * (x * x - lam)


def Hstar_pos(x: np.ndarray, lam: float, C: float, omega: float) -> np.ndarray:
    return U_S(x, lam) - (C * C) * x * x / (2.0 * omega * omega)


def M_ratio_env(
    x: np.ndarray,
    Ci: float,
    Cf: float,
    p: Params,
) -> np.ndarray:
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


def dU_tot_dx(
    x: np.ndarray,
    y: np.ndarray,
    lam: float,
    C: float,
) -> np.ndarray:
    return dU_S_dx(x, lam) + C * y


def dU_tot_dy(
    x: np.ndarray,
    y: np.ndarray,
    omega: float,
    C: float,
) -> np.ndarray:
    return omega * omega * y + C * x


# -------------------------------
# Numerical quadrature
# -------------------------------

def _adaptive_L_for_x(lam: float) -> float:
    return max(8.0, 2.5 + 1.8 * abs(lam))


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
            n_new = 2 * n - 1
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

        if prev_domain_val is not None and converged(
            prev_domain_val,
            I_refined,
            tol,
        ):
            return I_refined, L, n

        prev_domain_val = I_refined
        L *= expand_factor

    return prev_domain_val, L / expand_factor, n


def z_star_conv(
    lam: float,
    C: float,
    p: Params,
    tol: float,
) -> float:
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


def one_plus_chi2_segment_exact_conv(
    lam: float,
    Ci: float,
    Cf: float,
    p: Params,
    tol: float,
) -> float:
    Zi = z_star_conv(lam, Ci, p, tol)
    Zf = z_star_conv(lam, Cf, p, tol)

    L0 = _adaptive_L_for_x(lam)

    def integrand(xs: np.ndarray) -> np.ndarray:
        Hi = Hstar_pos(xs, lam, Ci, p.omega)
        Hf = Hstar_pos(xs, lam, Cf, p.omega)
        expo = -p.beta * (2.0 * Hf - Hi)
        return np.exp(np.clip(expo, -745.0, 700.0))

    integral, _, _ = integrate_1d_converged(
        integrand,
        L0=L0,
        tol=tol,
    )

    return max(
        float((Zi / max(Zf * Zf, 1e-300)) * integral),
        1e-300,
    )


def cumulative_log_chi2_exact_recursive(
    C_vals: np.ndarray,
    p: Params,
    tol: float,
) -> np.ndarray:
    out = np.zeros(len(C_vals), dtype=float)
    chi_cum = 0.0

    for j in range(1, len(C_vals)):
        Ci = float(C_vals[j - 1])
        Cf = float(C_vals[j])

        one_plus_chi2_seg = one_plus_chi2_segment_exact_conv(
            lam=p.lambda0,
            Ci=Ci,
            Cf=Cf,
            p=p,
            tol=tol,
        )

        chi_cum += math.log(one_plus_chi2_seg)
        out[j] = chi_cum

    return out


# -------------------------------
# Direct composite samplers
# -------------------------------

def metropolis_1d_samples(
    logpdf: Callable[[float], float],
    n_samples: int,
    rng: np.random.Generator,
    proposal_sigma: float = 1.0,
    burnin: int = METROPOLIS_BURNIN,
    thin: int = METROPOLIS_THIN,
    x_init: float = 0.0,
) -> np.ndarray:
    xs = np.empty(n_samples, dtype=float)
    x = float(x_init)
    logp_x = float(logpdf(x))

    total_steps = burnin + n_samples * thin
    kept = 0

    for step in range(total_steps):
        x_prop = x + proposal_sigma * rng.normal()
        logp_prop = float(logpdf(x_prop))
        log_alpha = logp_prop - logp_x

        if log_alpha >= 0.0 or math.log(rng.random()) < log_alpha:
            x = x_prop
            logp_x = logp_prop

        if step >= burnin and ((step - burnin + 1) % thin == 0):
            xs[kept] = x
            kept += 1

    return xs


def sample_reduced_equilibrium_x(
    n_samples: int,
    lam: float,
    C: float,
    p: Params,
    rng: np.random.Generator,
) -> np.ndarray:
    def logpdf_x(x: float) -> float:
        return -p.beta * Hstar_pos(
            np.array([x]),
            lam,
            C,
            p.omega,
        )[0]

    proposal_sigma_x = 1.1 + 0.18 * abs(lam) ** 0.5 + 0.20 * abs(C)

    return metropolis_1d_samples(
        logpdf=logpdf_x,
        n_samples=n_samples,
        rng=rng,
        proposal_sigma=proposal_sigma_x,
        burnin=METROPOLIS_BURNIN,
        thin=METROPOLIS_THIN,
        x_init=0.0,
    )


def sample_conditional_y_given_x(
    x: np.ndarray,
    C: float,
    p: Params,
    rng: np.random.Generator,
) -> np.ndarray:
    sigma_y = 1.0 / math.sqrt(max(p.beta * p.omega * p.omega, 1e-12))
    mean_y = -(C / (p.omega * p.omega)) * x
    return mean_y + sigma_y * rng.normal(size=x.size)


def sample_composite_equilibrium(
    n_samples: int,
    lam: float,
    C: float,
    p: Params,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    rng_x = np.random.default_rng(rng.integers(0, 2**32 - 1))
    rng_y = np.random.default_rng(rng.integers(0, 2**32 - 1))

    x = sample_reduced_equilibrium_x(
        n_samples=n_samples,
        lam=lam,
        C=C,
        p=p,
        rng=rng_x,
    )

    y = sample_conditional_y_given_x(
        x=x,
        C=C,
        p=p,
        rng=rng_y,
    )

    return x, y


# -------------------------------
# Local edge protocol
# -------------------------------

def C_protocol_segment(
    t: float,
    Ci: float,
    Cf: float,
    p: Params,
) -> float:
    if p.t_ramp <= 0.0:
        return Cf

    if t <= p.t_ramp:
        return Ci + (Cf - Ci) * (t / p.t_ramp)

    return Cf


def propagate_overdamped_langevin_segment(
    x0: np.ndarray,
    y0: np.ndarray,
    Ci: float,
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
        Ck = C_protocol_segment(t, Ci, Cf, p)

        fx = -p.mu * dU_tot_dx(x, y, p.lambda0, Ck)
        fy = -p.mu * dU_tot_dy(x, y, p.omega, Ck)

        x += fx * p.dt + noise_scale * rng.normal(size=ntraj)
        y += fy * p.dt + noise_scale * rng.normal(size=ntraj)

    return x, y


def repeated_protocol_series(
    C_vals: np.ndarray,
    p: Params,
) -> Tuple[np.ndarray, np.ndarray]:
    t_list = [0.0]
    c_list = [float(C_vals[0])]
    t_offset = 0.0

    for j in range(1, len(C_vals)):
        Ci = float(C_vals[j - 1])
        Cf = float(C_vals[j])

        t_list.append(t_offset)
        c_list.append(Ci)

        t_list.append(t_offset + p.t_ramp)
        c_list.append(Cf)

        t_list.append(t_offset + p.t_eq)
        c_list.append(Cf)

        t_offset += p.t_eq

    return np.array(t_list, dtype=float), np.array(c_list, dtype=float)


# -------------------------------
# Estimators
# -------------------------------

def evaluate_fwd(
    C_vals: np.ndarray,
    p: Params,
    n_samples: int,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    est_arr = np.zeros(len(C_vals), dtype=float)
    fwd_cum = 0.0

    for j in range(1, len(C_vals)):
        Ci = float(C_vals[j - 1])
        Cf = float(C_vals[j])

        rng_eq = np.random.default_rng(rng.integers(0, 2**32 - 1))

        xi_eq, yi_eq = sample_composite_equilibrium(
            n_samples=n_samples,
            lam=p.lambda0,
            C=Ci,
            p=p,
            rng=rng_eq,
        )

        du_fwd_seg = (
            composite_u(xi_eq, yi_eq, p.lambda0, Cf, p)
            - composite_u(xi_eq, yi_eq, p.lambda0, Ci, p)
        )

        avg_exp_fwd_seg = max(
            float(np.mean(np.exp(np.clip(-du_fwd_seg, -700.0, 700.0)))),
            1e-300,
        )

        fwd_cum += -(1.0 / p.beta) * math.log(avg_exp_fwd_seg)
        est_arr[j] = fwd_cum

    return {"est": est_arr}


def evaluate_reduced(
    C_vals: np.ndarray,
    p: Params,
    n_samples: int,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    est_minus_arr = np.zeros(len(C_vals), dtype=float)
    est_plus_arr = np.zeros(len(C_vals), dtype=float)
    chi_arr = np.zeros(len(C_vals), dtype=float)

    redm_cum = 0.0
    redp_cum = 0.0
    chi_cum = 0.0

    for j in range(1, len(C_vals)):
        Ci = float(C_vals[j - 1])
        Cf = float(C_vals[j])

        rng_eq = np.random.default_rng(rng.integers(0, 2**32 - 1))

        xi_eq, yi_eq = sample_composite_equilibrium(
            n_samples=n_samples,
            lam=p.lambda0,
            C=Ci,
            p=p,
            rng=rng_eq,
        )

        rng_dyn = np.random.default_rng(rng.integers(0, 2**32 - 1))

        xf, yf = propagate_overdamped_langevin_segment(
            x0=xi_eq,
            y0=yi_eq,
            Ci=Ci,
            Cf=Cf,
            p=p,
            rng=rng_dyn,
        )

        M_final = np.maximum(
            M_ratio_env(xf, Ci, Cf, p),
            1e-300,
        )

        avg_M_final = max(float(np.mean(M_final)), 1e-300)
        avg_Minv_final = max(float(np.mean(1.0 / M_final)), 1e-300)
        one_plus_chi2_seg = max(
            avg_M_final * avg_Minv_final,
            1e-300,
        )

        redm_cum += -(1.0 / p.beta) * math.log(
            avg_M_final / one_plus_chi2_seg
        )
        redp_cum += +(1.0 / p.beta) * math.log(avg_Minv_final)
        chi_cum += math.log(one_plus_chi2_seg)

        est_minus_arr[j] = redm_cum
        est_plus_arr[j] = redp_cum
        chi_arr[j] = chi_cum

    return {
        "est_minus": est_minus_arr,
        "est_plus": est_plus_arr,
        "chi": chi_arr,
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


def mare_metric(
    estimates: np.ndarray,
    exact: float,
    zero_tol: float = 1e-14,
) -> float:
    diffs = np.abs(estimates - exact)

    if abs(exact) > zero_tol:
        return float(np.mean(diffs / abs(exact)))

    return float(np.mean(diffs))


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
        t_ramp=10.0,
        t_eq=20.0,
        dt=1e-4,
    )

    quad_tol = 1e-8
    accuracy_threshold = 0.1
    n_rep = 5
    sample_schedule = [1000]

    C_vals = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        dtype=float,
    )

    n_targets = len(C_vals)
    S = len(sample_schedule)

    Z_star_vals = np.array(
        [
            z_star_conv(p.lambda0, float(C), p, tol=quad_tol)
            for C in C_vals
        ],
        dtype=float,
    )

    DF_exact_all = np.zeros_like(C_vals, dtype=float)

    for j in range(1, len(C_vals)):
        Zi = Z_star_vals[j - 1]
        Zf = Z_star_vals[j]

        df_seg = -(1.0 / p.beta) * math.log(
            max(Zf / Zi, 1e-300)
        )

        DF_exact_all[j] = DF_exact_all[j - 1] + df_seg

    LOG_CHI2_EXACT_all = cumulative_log_chi2_exact_recursive(
        C_vals=C_vals,
        p=p,
        tol=quad_tol,
    )

    FWD_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)
    REDM_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)
    REDP_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)
    CHI_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)

    print("\n=== RECURSIVE FORWARD FEP + TRAJECTORY REDUCED ESTIMATORS ===")
    print("Forward FEP: direct composite equilibrium sampling at each local initial endpoint.")
    print("Reduced (-): initial composite sampling, dynamics, M evaluated on final trajectory x_f.")
    print("Reduced (+): initial composite sampling, dynamics, M^{-1} evaluated on final trajectory x_f.")
    print("sampled segment divergence: 1 + chi_k^2 = <M(x_f)>_{X_i} <M(x_f)^(-1)>_{X_i}.")
    print("reported cumulative sampled divergence = sum_k log(1 + chi_k^2).")
    print("reported cumulative exact divergence   = sum_k log(1 + chi_{k,exact}^2).")
    print("threshold metric = mean absolute relative error when exact cumulative free energy is nonzero.")
    print("for exact zero, threshold metric = mean absolute error.")
    print(f"lambda0             = {p.lambda0}")
    print(f"t_ramp              = {p.t_ramp}")
    print(f"t_eq                = {p.t_eq}")
    print(f"local relax window  = {p.t_eq - p.t_ramp}")
    print(f"sample schedule     = {sample_schedule}")
    print(f"C ladder            = {C_vals}")
    print("========================================================================")

    for iN, N in enumerate(sample_schedule):
        print(f"\n[BUILD] sample size N = {N}")

        for rep in range(n_rep):
            seed_base = BASE_RANDOM_SEED + 10000 * iN + rep

            rng_fwd = np.random.default_rng(seed_base + 11)
            rng_red = np.random.default_rng(seed_base + 33)

            out_fwd = evaluate_fwd(
                C_vals=C_vals,
                p=p,
                n_samples=N,
                rng=rng_fwd,
            )

            out_red = evaluate_reduced(
                C_vals=C_vals,
                p=p,
                n_samples=N,
                rng=rng_red,
            )

            FWD_store[iN, rep, :] = out_fwd["est"]
            REDM_store[iN, rep, :] = out_red["est_minus"]
            REDP_store[iN, rep, :] = out_red["est_plus"]
            CHI_store[iN, rep, :] = out_red["chi"]

    DF_fwd_hit_reg = []
    DF_red_minus_hit_reg = []
    DF_red_plus_hit_reg = []

    N_FWD_hit_reg = []
    N_RED_MINUS_hit_reg = []
    N_RED_PLUS_hit_reg = []

    LOG_CHI2_SAMPLED_reg = []
    LOG_CHI2_EXACT_reg = []

    ERR_fwd_hit_reg = []
    ERR_red_minus_hit_reg = []
    ERR_red_plus_hit_reg = []

    def threshold_from_store(
        store: np.ndarray,
        j: int,
        df_exact: float,
    ) -> ThresholdResult:
        est_mean = np.nan
        metric_val = np.inf

        for iN, N in enumerate(sample_schedule):
            estimates = store[iN, :, j]
            metric_val = mare_metric(estimates, df_exact)
            est_mean = float(np.mean(estimates))

            if metric_val <= accuracy_threshold:
                return ThresholdResult(
                    estimate_at_hit=est_mean,
                    metric_at_hit=metric_val,
                    n_hit=N,
                    i_hit=iN,
                    reached=True,
                )

        return ThresholdResult(
            estimate_at_hit=est_mean,
            metric_at_hit=metric_val,
            n_hit=sample_schedule[-1],
            i_hit=len(sample_schedule) - 1,
            reached=False,
        )

    for j, Cf in enumerate(C_vals):
        df_exact = float(DF_exact_all[j])
        log_chi2_sampled = float(np.mean(CHI_store[-1, :, j]))
        log_chi2_exact = float(LOG_CHI2_EXACT_all[j])

        LOG_CHI2_SAMPLED_reg.append(log_chi2_sampled)
        LOG_CHI2_EXACT_reg.append(log_chi2_exact)

        fwd_res = threshold_from_store(FWD_store, j, df_exact)
        redm_res = threshold_from_store(REDM_store, j, df_exact)
        redp_res = threshold_from_store(REDP_store, j, df_exact)

        err_fwd = absolute_relative_error(
            fwd_res.estimate_at_hit,
            df_exact,
        )
        err_redm = absolute_relative_error(
            redm_res.estimate_at_hit,
            df_exact,
        )
        err_redp = absolute_relative_error(
            redp_res.estimate_at_hit,
            df_exact,
        )

        print(f"\n[RUN] target C_f = {Cf:.3f}")
        print(f"  exact cumulative reference              = {df_exact:.12f}")
        print(f"  sampled cumulative sum log(1+chi_k^2)   = {log_chi2_sampled:.12f}")
        print(f"  exact   cumulative sum log(1+chi_k^2)   = {log_chi2_exact:.12f}")
        print(f"  abs diff in cumulative divergence       = {abs(log_chi2_sampled - log_chi2_exact):.12e}")
        print(f"  target threshold metric                 = {accuracy_threshold:.3e}")

        if abs(df_exact) > 1e-14:
            print("  threshold metric type                   = mean absolute relative error")
            print("  reported point error type               = absolute relative error")
        else:
            print("  threshold metric type                   = mean absolute error")
            print("  reported point error type               = absolute error")

        print(f"  strict recursive forward FEP mean@hit   = {fwd_res.estimate_at_hit:.12f}")
        print(f"  traj reduced (-) mean@hit               = {redm_res.estimate_at_hit:.12f}")
        print(f"  traj reduced (+) mean@hit               = {redp_res.estimate_at_hit:.12f}")
        print(f"  forward metric@hit                      = {fwd_res.metric_at_hit:.12f}")
        print(f"  reduced (-) metric@hit                  = {redm_res.metric_at_hit:.12f}")
        print(f"  reduced (+) metric@hit                  = {redp_res.metric_at_hit:.12f}")
        print(f"  FWD absolute relative error@hit         = {err_fwd}")
        print(f"  RED(-) absolute relative error@hit      = {err_redm}")
        print(f"  RED(+) absolute relative error@hit      = {err_redp}")

        if not fwd_res.reached:
            print("  [warn] strict recursive forward FEP did not reach threshold within schedule")
        if not redm_res.reached:
            print("  [warn] trajectory (-) did not reach threshold within schedule")
        if not redp_res.reached:
            print("  [warn] trajectory (+) did not reach threshold within schedule")

        DF_fwd_hit_reg.append(fwd_res.estimate_at_hit)
        DF_red_minus_hit_reg.append(redm_res.estimate_at_hit)
        DF_red_plus_hit_reg.append(redp_res.estimate_at_hit)

        N_FWD_hit_reg.append(fwd_res.n_hit)
        N_RED_MINUS_hit_reg.append(redm_res.n_hit)
        N_RED_PLUS_hit_reg.append(redp_res.n_hit)

        ERR_fwd_hit_reg.append(err_fwd)
        ERR_red_minus_hit_reg.append(err_redm)
        ERR_red_plus_hit_reg.append(err_redp)

    Cf_reg_arr = np.array(C_vals)
    DF_exact_reg = np.array(DF_exact_all)

    DF_fwd_hit_reg = np.array(DF_fwd_hit_reg)
    DF_red_minus_hit_reg = np.array(DF_red_minus_hit_reg)
    DF_red_plus_hit_reg = np.array(DF_red_plus_hit_reg)

    LOG_CHI2_SAMPLED_reg = np.array(LOG_CHI2_SAMPLED_reg)
    LOG_CHI2_EXACT_reg = np.array(LOG_CHI2_EXACT_reg)

    N_FWD_hit_reg = np.array(N_FWD_hit_reg, dtype=float)
    N_RED_MINUS_hit_reg = np.array(N_RED_MINUS_hit_reg, dtype=float)
    N_RED_PLUS_hit_reg = np.array(N_RED_PLUS_hit_reg, dtype=float)

    ERR_fwd_hit_reg = np.array(ERR_fwd_hit_reg, dtype=float)
    ERR_red_minus_hit_reg = np.array(ERR_red_minus_hit_reg, dtype=float)
    ERR_red_plus_hit_reg = np.array(ERR_red_plus_hit_reg, dtype=float)

    save_numerical_data(
        DATA_PATH,
        C_vals=C_vals,
        Z_star_vals=Z_star_vals,
        DF_exact_all=DF_exact_all,
        LOG_CHI2_EXACT_all=LOG_CHI2_EXACT_all,
        FWD_store=FWD_store,
        REDM_store=REDM_store,
        REDP_store=REDP_store,
        CHI_store=CHI_store,
        Cf_reg_arr=Cf_reg_arr,
        DF_exact_reg=DF_exact_reg,
        DF_fwd_hit_reg=DF_fwd_hit_reg,
        DF_red_minus_hit_reg=DF_red_minus_hit_reg,
        DF_red_plus_hit_reg=DF_red_plus_hit_reg,
        LOG_CHI2_SAMPLED_reg=LOG_CHI2_SAMPLED_reg,
        LOG_CHI2_EXACT_reg=LOG_CHI2_EXACT_reg,
        N_FWD_hit_reg=N_FWD_hit_reg,
        N_RED_MINUS_hit_reg=N_RED_MINUS_hit_reg,
        N_RED_PLUS_hit_reg=N_RED_PLUS_hit_reg,
        ERR_fwd_hit_reg=ERR_fwd_hit_reg,
        ERR_red_minus_hit_reg=ERR_red_minus_hit_reg,
        ERR_red_plus_hit_reg=ERR_red_plus_hit_reg,
        beta=np.array([p.beta], dtype=float),
        lambda0=np.array([p.lambda0], dtype=float),
        omega=np.array([p.omega], dtype=float),
        mu=np.array([p.mu], dtype=float),
        t_ramp=np.array([p.t_ramp], dtype=float),
        t_eq=np.array([p.t_eq], dtype=float),
        dt=np.array([p.dt], dtype=float),
        quad_tol=np.array([quad_tol], dtype=float),
        accuracy_threshold=np.array([accuracy_threshold], dtype=float),
        n_rep=np.array([n_rep], dtype=int),
        sample_schedule=np.array(sample_schedule, dtype=int),
        base_random_seed=np.array([BASE_RANDOM_SEED], dtype=int),
        metropolis_burnin=np.array([METROPOLIS_BURNIN], dtype=int),
        metropolis_thin=np.array([METROPOLIS_THIN], dtype=int),
    )

    # ---------------- Plot 1: free-energy estimates ----------------

    fig1, axes1 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.84,
    )
    ax1 = axes1[0]

    ax1.plot(Cf_reg_arr, DF_exact_reg, "-k", label="Exact")
    ax1.plot(Cf_reg_arr, DF_fwd_hit_reg, "o", label="Forward FEP")
    ax1.plot(Cf_reg_arr, DF_red_minus_hit_reg, "s", label="Eq.")
    ax1.plot(Cf_reg_arr, DF_red_plus_hit_reg, "^", label="Eq.")

    prl_ax_minimal(ax1)
    ax1.set_xlabel(r"$C_f$")
    ax1.set_ylabel(r"$\Delta F^*_\mathcal{S}$")
    add_inner_legend(ax1, LEGEND_CFG_1)

    save_figure(
        fig1,
        GENERATED_FIGURE_DIR / "free_energy_vs_final_coupling.png",
        show=False,
    )

    # ---------------- Plot 2: cumulative divergence ----------------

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
        "s--g",
        label="Sampled",
    )

    prl_ax_minimal(ax2)
    ax2.set_xlabel(r"$C_f$")
    ax2.set_ylabel(r"$\sum_k \log(1+\chi_k^2)$")
    add_inner_legend(ax2, LEGEND_CFG_2)

    save_figure(
        fig2,
        GENERATED_FIGURE_DIR / "cumulative_log_chi_squared_vs_final_coupling.png",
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

    ax3.plot(Cf_reg_arr, N_FWD_hit_reg, "o-", label="Forward FEP")
    ax3.plot(Cf_reg_arr, N_RED_MINUS_hit_reg, "s-", label="Eq.")
    ax3.plot(Cf_reg_arr, N_RED_PLUS_hit_reg, "^-", label="Eq.")

    prl_ax_minimal(ax3)
    ax3.set_yscale("log")
    ax3.set_xlabel(r"$C_f$")
    ax3.set_ylabel(r"$N_{\mathrm{hit}}$")
    add_inner_legend(ax3, LEGEND_CFG_3)

    save_figure(
        fig3,
        GENERATED_FIGURE_DIR / "sample_size_at_accuracy_threshold_vs_final_coupling.png",
        show=False,
    )

    # ---------------- Plot 4: free-energy relative errors ----------------

    fig4, axes4 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.78,
    )
    ax4 = axes4[0]

    ax4.plot(Cf_reg_arr, ERR_fwd_hit_reg, "o-", label="Forward FEP")
    ax4.plot(Cf_reg_arr, ERR_red_minus_hit_reg, "s-", label="Eq.")
    ax4.plot(Cf_reg_arr, ERR_red_plus_hit_reg, "^-", label="Eq.")

    prl_ax_minimal(ax4)
    ax4.set_xlabel(r"$C_f$")
    ax4.set_ylabel(r"$\varepsilon_{\mathrm{rel}}$")
    add_inner_legend(ax4, LEGEND_CFG_4)

    save_figure(
        fig4,
        GENERATED_FIGURE_DIR / "free_energy_relative_error_vs_final_coupling.png",
        show=False,
    )

    # ---------------- Plot 5: recursive coupling protocol ----------------

    fig5, axes5 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.68,
    )
    ax5 = axes5[0]

    t_protocol, C_protocol = repeated_protocol_series(C_vals, p)

    ax5.plot(t_protocol, C_protocol, "-k")
    ax5.plot(t_protocol, C_protocol, "o", color="black", ms=3.0)

    prl_ax_minimal(ax5)
    ax5.set_xlabel(r"$t$")
    ax5.set_ylabel(r"$C(t)$")

    save_figure(
        fig5,
        GENERATED_FIGURE_DIR / "recursive_coupling_protocol.png",
        show=False,
    )


if __name__ == "__main__":
    main()