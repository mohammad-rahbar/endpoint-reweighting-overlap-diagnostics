# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


# -------------------------------
# Repository-relative paths
# -------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
GENERATED_FIGURE_DIR = ROOT / "figures" / "generated"

DATA_FILENAME = "bar_mbar_recursive_endpoint_validation.npz"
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
    "bbox_to_anchor": (0.80, 0.98),
    "fontsize": 7.2,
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
    "handlelength": 1.4,
    "borderpad": 0.25,
    "labelspacing": 0.20,
    "handletextpad": 0.35,
    "borderaxespad": 0.20,
}

LEGEND_CFG_3 = {
    "loc": "upper left",
    "bbox_to_anchor": (0.03, 0.98),
    "fontsize": 7.2,
    "handlelength": 1.1,
    "borderpad": 0.25,
    "labelspacing": 0.20,
    "handletextpad": 0.35,
    "borderaxespad": 0.20,
}

LEGEND_CFG_4 = {
    "loc": "upper left",
    "bbox_to_anchor": (0.72, 0.98),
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
# Direct composite equilibrium samplers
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
# BAR / MBAR utilities
# -------------------------------

def _logsumexp(a: np.ndarray, axis=None) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    amax = np.max(a, axis=axis, keepdims=True)
    out = amax + np.log(np.sum(np.exp(a - amax), axis=axis, keepdims=True))

    if axis is None:
        return float(out.squeeze())

    return np.squeeze(out, axis=axis)


def solve_bar_two_state(
    u0_on_s0: np.ndarray,
    u1_on_s0: np.ndarray,
    u0_on_s1: np.ndarray,
    u1_on_s1: np.ndarray,
    n0: int,
    n1: int,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> float:
    c = math.log(n1 / n0)

    du01_s0 = u1_on_s0 - u0_on_s0
    du10_s1 = u0_on_s1 - u1_on_s1

    def g(df: float) -> float:
        left = np.mean(
            1.0 / (
                1.0 + np.exp(
                    np.clip(
                        du01_s0 - df - c,
                        -700.0,
                        700.0,
                    )
                )
            )
        )

        right = np.mean(
            1.0 / (
                1.0 + np.exp(
                    np.clip(
                        du10_s1 + df + c,
                        -700.0,
                        700.0,
                    )
                )
            )
        )

        return float(left - right)

    a = -300.0
    b = 300.0
    ga = g(a)
    gb = g(b)

    expand_count = 0

    while ga * gb > 0.0 and expand_count < 20:
        a *= 1.5
        b *= 1.5
        ga = g(a)
        gb = g(b)
        expand_count += 1

    if ga * gb > 0.0:
        fwd = -math.log(
            max(
                np.mean(np.exp(np.clip(-du01_s0, -700.0, 700.0))),
                1e-300,
            )
        )

        bwd = math.log(
            max(
                np.mean(np.exp(np.clip(-du10_s1, -700.0, 700.0))),
                1e-300,
            )
        )

        return 0.5 * (fwd + bwd)

    for _ in range(max_iter):
        m = 0.5 * (a + b)
        gm = g(m)

        if abs(gm) < tol or abs(b - a) < tol:
            return m

        if ga * gm <= 0.0:
            b = m
            gb = gm
        else:
            a = m
            ga = gm

    return 0.5 * (a + b)


def solve_mbar(
    u_kn: np.ndarray,
    N_k: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 10000,
) -> np.ndarray:
    K, _ = u_kn.shape
    f_k = np.zeros(K, dtype=float)
    log_Nk = np.log(np.maximum(N_k.astype(float), 1.0))

    for _ in range(max_iter):
        log_denom_n = _logsumexp(
            log_Nk[:, None] + f_k[:, None] - u_kn,
            axis=0,
        )

        f_new = np.empty_like(f_k)

        for k in range(K):
            f_new[k] = -_logsumexp(
                -u_kn[k, :] - log_denom_n,
                axis=0,
            )

        f_new -= f_new[0]

        if np.max(np.abs(f_new - f_k)) < tol:
            return f_new

        f_k = f_new

    return f_k


def mbar_prefix_estimate(
    x_blocks: List[np.ndarray],
    y_blocks: List[np.ndarray],
    C_prefix: np.ndarray,
    p: Params,
) -> float:
    K = len(C_prefix)

    if K <= 1:
        return 0.0

    N_k = np.array([len(x_blocks[k]) for k in range(K)], dtype=int)

    x_all = np.concatenate(x_blocks[:K])
    y_all = np.concatenate(y_blocks[:K])

    u_kn = np.empty((K, x_all.size), dtype=float)

    for k, Ck in enumerate(C_prefix):
        u_kn[k, :] = composite_u(
            x_all,
            y_all,
            p.lambda0,
            float(Ck),
            p,
        )

    f_k = solve_mbar(
        u_kn=u_kn,
        N_k=N_k,
        tol=1e-10,
        max_iter=10000,
    )

    return float((f_k[-1] - f_k[0]) / p.beta)


# -------------------------------
# Estimators
# -------------------------------

def evaluate_bar(
    C_vals: np.ndarray,
    p: Params,
    n_samples: int,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    est_arr = np.zeros(len(C_vals), dtype=float)
    bar_cum = 0.0

    for j in range(1, len(C_vals)):
        Ci = float(C_vals[j - 1])
        Cf = float(C_vals[j])

        rng_i = np.random.default_rng(rng.integers(0, 2**32 - 1))
        rng_f = np.random.default_rng(rng.integers(0, 2**32 - 1))

        xi, yi = sample_composite_equilibrium(
            n_samples=n_samples,
            lam=p.lambda0,
            C=Ci,
            p=p,
            rng=rng_i,
        )

        xf, yf = sample_composite_equilibrium(
            n_samples=n_samples,
            lam=p.lambda0,
            C=Cf,
            p=p,
            rng=rng_f,
        )

        ui_on_i = composite_u(xi, yi, p.lambda0, Ci, p)
        uf_on_i = composite_u(xi, yi, p.lambda0, Cf, p)
        ui_on_f = composite_u(xf, yf, p.lambda0, Ci, p)
        uf_on_f = composite_u(xf, yf, p.lambda0, Cf, p)

        delta_f_seg = solve_bar_two_state(
            u0_on_s0=ui_on_i,
            u1_on_s0=uf_on_i,
            u0_on_s1=ui_on_f,
            u1_on_s1=uf_on_f,
            n0=n_samples,
            n1=n_samples,
            tol=1e-10,
            max_iter=300,
        )

        bar_cum += delta_f_seg / p.beta
        est_arr[j] = bar_cum

    return {"est": est_arr}


def evaluate_mbar(
    C_vals: np.ndarray,
    p: Params,
    n_samples: int,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    est_arr = np.zeros(len(C_vals), dtype=float)

    x_blocks: List[np.ndarray] = []
    y_blocks: List[np.ndarray] = []

    for j in range(len(C_vals)):
        Cj = float(C_vals[j])
        rng_j = np.random.default_rng(rng.integers(0, 2**32 - 1))

        xj, yj = sample_composite_equilibrium(
            n_samples=n_samples,
            lam=p.lambda0,
            C=Cj,
            p=p,
            rng=rng_j,
        )

        x_blocks.append(xj)
        y_blocks.append(yj)

        if j >= 1:
            est_arr[j] = mbar_prefix_estimate(
                x_blocks=x_blocks,
                y_blocks=y_blocks,
                C_prefix=C_vals[:j + 1],
                p=p,
            )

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

        xi, yi = sample_composite_equilibrium(
            n_samples=n_samples,
            lam=p.lambda0,
            C=Ci,
            p=p,
            rng=rng_eq,
        )

        rng_dyn = np.random.default_rng(rng.integers(0, 2**32 - 1))

        xf, yf = propagate_overdamped_langevin_segment(
            x0=xi,
            y0=yi,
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


def mean_absolute_relative_error(
    estimates: np.ndarray,
    exact: float,
    zero_tol: float = 1e-14,
) -> float:
    estimates = np.asarray(estimates, dtype=float)

    if abs(exact) > zero_tol:
        return float(np.mean(np.abs(estimates - exact) / abs(exact)))

    return float(np.mean(np.abs(estimates - exact)))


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

    BAR_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)
    MBAR_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)
    REDM_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)
    REDP_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)
    CHI_store = np.full((S, n_rep, n_targets), np.nan, dtype=float)

    print("\n=== RECURSIVE BAR / MBAR + TRAJECTORY REDUCED ESTIMATORS ===")
    print("BAR: direct composite equilibrium sampling at both segment endpoints.")
    print("MBAR: direct composite equilibrium sampling at every ladder state.")
    print("Reduced (-): initial composite-equilibrium sampling, dynamics, M on final trajectory x_f.")
    print("Reduced (+): initial composite-equilibrium sampling, dynamics, M^{-1} on final trajectory x_f.")
    print("sampled segment divergence: 1 + chi_k^2 = <M(x_f)>_{X_i} <M(x_f)^(-1)>_{X_i}.")
    print("reported cumulative sampled divergence = sum_k log(1 + chi_k^2).")
    print("reported cumulative exact divergence   = sum_k log(1 + chi_k^2).")
    print(f"lambda0             = {p.lambda0}")
    print(f"t_ramp              = {p.t_ramp}")
    print(f"t_eq                = {p.t_eq}")
    print(f"local relax window  = {p.t_eq - p.t_ramp}")
    print(f"sample schedule     = {sample_schedule}")
    print(f"C ladder            = {C_vals}")
    print("============================================================")

    for iN, N in enumerate(sample_schedule):
        print(f"\n[BUILD] sample size N = {N}")

        for rep in range(n_rep):
            seed_base = BASE_RANDOM_SEED + 10000 * iN + rep

            rng_bar = np.random.default_rng(seed_base + 11)
            rng_mbar = np.random.default_rng(seed_base + 22)
            rng_red = np.random.default_rng(seed_base + 33)

            out_bar = evaluate_bar(
                C_vals=C_vals,
                p=p,
                n_samples=N,
                rng=rng_bar,
            )

            out_mbar = evaluate_mbar(
                C_vals=C_vals,
                p=p,
                n_samples=N,
                rng=rng_mbar,
            )

            out_red = evaluate_reduced(
                C_vals=C_vals,
                p=p,
                n_samples=N,
                rng=rng_red,
            )

            BAR_store[iN, rep, :] = out_bar["est"]
            MBAR_store[iN, rep, :] = out_mbar["est"]
            REDM_store[iN, rep, :] = out_red["est_minus"]
            REDP_store[iN, rep, :] = out_red["est_plus"]
            CHI_store[iN, rep, :] = out_red["chi"]

    def threshold_from_store(
        store: np.ndarray,
        j: int,
        df_exact: float,
    ) -> ThresholdResult:
        est_mean = np.nan
        metric_val = np.inf

        for iN, N in enumerate(sample_schedule):
            estimates = store[iN, :, j]
            metric_val = mean_absolute_relative_error(
                estimates,
                df_exact,
            )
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

    DF_bar_hit_reg = []
    DF_mbar_hit_reg = []
    DF_red_minus_hit_reg = []
    DF_red_plus_hit_reg = []

    N_BAR_hit_reg = []
    N_MBAR_hit_reg = []
    N_RED_MINUS_hit_reg = []
    N_RED_PLUS_hit_reg = []

    LOG_CHI2_SAMPLED_reg = []
    LOG_CHI2_EXACT_reg = []

    ERR_bar_hit_reg = []
    ERR_mbar_hit_reg = []
    ERR_red_minus_hit_reg = []
    ERR_red_plus_hit_reg = []

    for j, Cf in enumerate(C_vals):
        df_exact = float(DF_exact_all[j])
        log_chi2_sampled = float(np.mean(CHI_store[-1, :, j]))
        log_chi2_exact = float(LOG_CHI2_EXACT_all[j])

        LOG_CHI2_SAMPLED_reg.append(log_chi2_sampled)
        LOG_CHI2_EXACT_reg.append(log_chi2_exact)

        bar_res = threshold_from_store(BAR_store, j, df_exact)
        mbar_res = threshold_from_store(MBAR_store, j, df_exact)
        redm_res = threshold_from_store(REDM_store, j, df_exact)
        redp_res = threshold_from_store(REDP_store, j, df_exact)

        err_bar = absolute_relative_error(
            bar_res.estimate_at_hit,
            df_exact,
        )
        err_mbar = absolute_relative_error(
            mbar_res.estimate_at_hit,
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
        print(f"  cumulative sampled sum log(1+chi_k^2)   = {log_chi2_sampled:.12f}")
        print(f"  cumulative exact   sum log(1+chi_k^2)   = {log_chi2_exact:.12f}")
        print(f"  abs diff in cumulative divergence       = {abs(log_chi2_sampled - log_chi2_exact):.12e}")
        print(f"  target threshold metric                 = {accuracy_threshold:.3e}")
        print(f"  successive BAR mean@hit                 = {bar_res.estimate_at_hit:.12f}")
        print(f"  ladder MBAR mean@hit                    = {mbar_res.estimate_at_hit:.12f}")
        print(f"  traj reduced (-) mean@hit               = {redm_res.estimate_at_hit:.12f}")
        print(f"  traj reduced (+) mean@hit               = {redp_res.estimate_at_hit:.12f}")
        print(f"  BAR metric@hit                          = {bar_res.metric_at_hit:.12f}")
        print(f"  MBAR metric@hit                         = {mbar_res.metric_at_hit:.12f}")
        print(f"  RED(-) metric@hit                       = {redm_res.metric_at_hit:.12f}")
        print(f"  RED(+) metric@hit                       = {redp_res.metric_at_hit:.12f}")

        if not bar_res.reached:
            print("  [warn] successive BAR did not reach threshold within schedule")
        if not mbar_res.reached:
            print("  [warn] ladder MBAR did not reach threshold within schedule")
        if not redm_res.reached:
            print("  [warn] trajectory (-) did not reach threshold within schedule")
        if not redp_res.reached:
            print("  [warn] trajectory (+) did not reach threshold within schedule")

        DF_bar_hit_reg.append(bar_res.estimate_at_hit)
        DF_mbar_hit_reg.append(mbar_res.estimate_at_hit)
        DF_red_minus_hit_reg.append(redm_res.estimate_at_hit)
        DF_red_plus_hit_reg.append(redp_res.estimate_at_hit)

        N_BAR_hit_reg.append(bar_res.n_hit)
        N_MBAR_hit_reg.append(mbar_res.n_hit)
        N_RED_MINUS_hit_reg.append(redm_res.n_hit)
        N_RED_PLUS_hit_reg.append(redp_res.n_hit)

        ERR_bar_hit_reg.append(err_bar)
        ERR_mbar_hit_reg.append(err_mbar)
        ERR_red_minus_hit_reg.append(err_redm)
        ERR_red_plus_hit_reg.append(err_redp)

    Cf_reg_arr = np.array(C_vals)
    DF_exact_reg = np.array(DF_exact_all)

    DF_bar_hit_reg = np.array(DF_bar_hit_reg)
    DF_mbar_hit_reg = np.array(DF_mbar_hit_reg)
    DF_red_minus_hit_reg = np.array(DF_red_minus_hit_reg)
    DF_red_plus_hit_reg = np.array(DF_red_plus_hit_reg)

    LOG_CHI2_SAMPLED_reg = np.array(LOG_CHI2_SAMPLED_reg)
    LOG_CHI2_EXACT_reg = np.array(LOG_CHI2_EXACT_reg)

    N_BAR_hit_reg = np.array(N_BAR_hit_reg, dtype=float)
    N_MBAR_hit_reg = np.array(N_MBAR_hit_reg, dtype=float)
    N_RED_MINUS_hit_reg = np.array(N_RED_MINUS_hit_reg, dtype=float)
    N_RED_PLUS_hit_reg = np.array(N_RED_PLUS_hit_reg, dtype=float)

    ERR_bar_hit_reg = np.array(ERR_bar_hit_reg, dtype=float)
    ERR_mbar_hit_reg = np.array(ERR_mbar_hit_reg, dtype=float)
    ERR_red_minus_hit_reg = np.array(ERR_red_minus_hit_reg, dtype=float)
    ERR_red_plus_hit_reg = np.array(ERR_red_plus_hit_reg, dtype=float)

    save_numerical_data(
        DATA_PATH,
        C_vals=C_vals,
        Z_star_vals=Z_star_vals,
        DF_exact_all=DF_exact_all,
        LOG_CHI2_EXACT_all=LOG_CHI2_EXACT_all,
        BAR_store=BAR_store,
        MBAR_store=MBAR_store,
        REDM_store=REDM_store,
        REDP_store=REDP_store,
        CHI_store=CHI_store,
        Cf_reg_arr=Cf_reg_arr,
        DF_exact_reg=DF_exact_reg,
        DF_bar_hit_reg=DF_bar_hit_reg,
        DF_mbar_hit_reg=DF_mbar_hit_reg,
        DF_red_minus_hit_reg=DF_red_minus_hit_reg,
        DF_red_plus_hit_reg=DF_red_plus_hit_reg,
        LOG_CHI2_SAMPLED_reg=LOG_CHI2_SAMPLED_reg,
        LOG_CHI2_EXACT_reg=LOG_CHI2_EXACT_reg,
        N_BAR_hit_reg=N_BAR_hit_reg,
        N_MBAR_hit_reg=N_MBAR_hit_reg,
        N_RED_MINUS_hit_reg=N_RED_MINUS_hit_reg,
        N_RED_PLUS_hit_reg=N_RED_PLUS_hit_reg,
        ERR_bar_hit_reg=ERR_bar_hit_reg,
        ERR_mbar_hit_reg=ERR_mbar_hit_reg,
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

    fig1, axes1 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.84,
    )
    ax1 = axes1[0]

    ax1.plot(Cf_reg_arr, DF_exact_reg, "-k", label="Exact")
    ax1.plot(Cf_reg_arr, DF_bar_hit_reg, "o", label="BAR")
    ax1.plot(Cf_reg_arr, DF_mbar_hit_reg, "v", label="MBAR")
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

    fig3, axes3 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.78,
    )
    ax3 = axes3[0]

    ax3.plot(Cf_reg_arr, N_BAR_hit_reg, "o-", label="BAR")
    ax3.plot(Cf_reg_arr, N_MBAR_hit_reg, "v-", label="MBAR")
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

    fig4, axes4 = prl_figure(
        ncols=1,
        nrows=1,
        width_pt=246.0,
        hratio=0.78,
    )
    ax4 = axes4[0]

    ax4.plot(Cf_reg_arr, ERR_bar_hit_reg, "o-", label="BAR")
    ax4.plot(Cf_reg_arr, ERR_mbar_hit_reg, "v-", label="MBAR")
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