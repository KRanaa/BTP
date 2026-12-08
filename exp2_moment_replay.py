"""
Experiment 2: Fixed-stream replay of Adam moments
=================================================

Reproduces the "Fixed-stream replay" experiment of the paper
"Balanced Stochastic Rounding for Gradient Averaging".

Setup (from the paper)
----------------------
* One FIXED gradient stream: 150 steps, 16 workers, 64 coordinates, with a
  decaying common gradient, centred worker offsets and small noise.
* Replay 4-bit quantization (same shared per-step grid as Experiment 1) with
  200 rounding seeds, Adam betas (0.9, 0.99).
* Compare against the exact (unquantized) stream:
    1. first-moment MSE            E ||delta m_T||^2
    2. signed second-moment excess sum_j delta v_{T,j}
    3. squared Adam-direction error ||dir_q - dir_exact||^2
* RTN is deterministic on this stream.
* Exact predictions (Corollary 3), with V_s = E||eps_s||^2 per step:
    E||delta m_T||^2     = (1-b1)^2 * sum_s b1^(2(T-s)) * V_s
    E sum_j delta v_T,j  = (1-b2)   * sum_s b2^(T-s)    * V_s
  (valid for unbiased couplings: SR, STRAT, CRN; RTN is biased and CQ*
  has no closed form here, so those two show NaN predictions).
* Fig. 1(c): first-moment MSE divided by SR's mean, with 95% paired-seed
  bootstrap intervals for the ratio of means (10,000 resamples).

NOTE: the paper does not give the exact stream constants. The stream below
(decay time-constant, offset size, noise size) is a reasonable choice and all
constants are command-line arguments, so absolute numbers will differ from
the paper but the pattern (STRAT << SR, predictions inside the empirical
intervals) should reproduce.

STRAT here ALWAYS uses your quantize_strat_fractional_protocol from
strat_fractional_protocol.py (needs torch + torchvision installed).

Files needed in the same folder:
    exp1_matched_inputs.py, strat_fractional_protocol.py

Usage
-----
    python exp2_moment_replay.py             # full run (200 seeds)
    python exp2_moment_replay.py --quick     # 10 seeds smoke test

Outputs (in --out-dir, default ./exp2_results):
    raw_results.csv      one row per (method, rounding seed)
    summary.csv          means, 95% t-intervals, exact predictions, ratios to SR
    fig_moment_replay.png  (needs matplotlib)
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from exp1_matched_inputs import (
    METHODS, exact_prediction, make_user_strat, quantize, shared_grid, t_crit,
)

UNBIASED = ("SR", "STRAT", "CRN")


# ---------------------------------------------------------------------------
# Fixed gradient stream
# ---------------------------------------------------------------------------

def make_stream(steps, workers, dim, seed, tau, offset_std, noise_std):
    """
    g_t^(w) = a * exp(-t/tau) + o_w + noise_{t,w}
      a        ~ N(0,1)^d         decaying common gradient
      o_w      centred across workers (sum_w o_w = 0), std offset_std
      noise    N(0, noise_std^2)  small, fresh every step
    Returns array of shape (steps, workers, dim).
    """
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(dim)
    offsets = rng.standard_normal((workers, dim)) * offset_std
    offsets -= offsets.mean(axis=0, keepdims=True)
    noise = rng.standard_normal((steps, workers, dim)) * noise_std
    decay = np.exp(-np.arange(steps) / tau)[:, None, None]
    return a[None, None, :] * decay + offsets[None, :, :] + noise


# ---------------------------------------------------------------------------
# Adam moment recurrences
# ---------------------------------------------------------------------------

def adam_direction(m, v, t, b1, b2, eps0=1e-8):
    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)
    return m_hat / (np.sqrt(v_hat) + eps0)


def run_reference(stream_mean, b1, b2):
    d = stream_mean.shape[1]
    m = np.zeros(d)
    v = np.zeros(d)
    for g in stream_mean:
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g**2
    return m, v


def run_quantized(method, stream, deltas, qmax, ref, args, rng, user_strat):
    b1, b2 = args.beta1, args.beta2
    T = stream.shape[0]
    d = stream.shape[2]
    m = np.zeros(d)
    v = np.zeros(d)
    for s in range(T):
        G = stream[s]
        Q = quantize(method, G, deltas[s], qmax, rng, user_strat)
        g_q = Q.mean(axis=0)
        m = b1 * m + (1 - b1) * g_q
        v = b2 * v + (1 - b2) * g_q**2
    m_ref, v_ref, dir_ref = ref
    dm = m - m_ref
    dv = v - v_ref
    dir_q = adam_direction(m, v, T, b1, b2)
    return {
        "first_moment_mse": float(np.sum(dm**2)),
        "second_moment_signed_excess": float(np.sum(dv)),
        "adam_direction_sq_error": float(np.sum((dir_q - dir_ref) ** 2)),
    }


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def mean_ci(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 2:
        return float(x.mean()), 0.0
    half = t_crit(n) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(half)


def bootstrap_ratio(num, den, resamples, rng):
    """95% paired-seed bootstrap interval for mean(num)/mean(den)."""
    n = len(num)
    idx = rng.integers(0, n, size=(resamples, n))
    ratios = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(num.mean() / den.mean()), float(lo), float(hi)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Experiment 2: fixed-stream Adam-moment replay")
    ap.add_argument("--seeds", type=int, default=200, help="rounding seeds")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.99)
    ap.add_argument("--tau", type=float, default=50.0, help="decay time constant of common gradient")
    ap.add_argument("--offset-std", type=float, default=0.5)
    ap.add_argument("--noise-std", type=float, default=0.05)
    ap.add_argument("--stream-seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=10_000, help="bootstrap resamples")
    ap.add_argument("--out-dir", type=str, default="./exp2_results")
    ap.add_argument("--quick", action="store_true", help="10 seeds, 1000 bootstrap resamples")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.boot = 10, 1000

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    user_strat = make_user_strat("fractional")  # STRAT = your fractional protocol
    print("STRAT implementation: fractional (quantize_strat_fractional_protocol)")

    # ---- fixed stream, grids, exact reference ----
    stream = make_stream(args.steps, args.workers, args.dim, args.stream_seed,
                         args.tau, args.offset_std, args.noise_std)
    T = args.steps
    grids = [shared_grid(stream[s], args.bits) for s in range(T)]
    deltas = np.array([g[0] for g in grids])
    qmax = grids[0][1]

    stream_mean = stream.mean(axis=1)  # exact worker average per step
    m_ref, v_ref = run_reference(stream_mean, args.beta1, args.beta2)
    dir_ref = adam_direction(m_ref, v_ref, T, args.beta1, args.beta2)
    ref = (m_ref, v_ref, dir_ref)

    # ---- exact predictions (Corollary 3) ----
    s_idx = np.arange(1, T + 1)
    w_m = (1 - args.beta1) ** 2 * args.beta1 ** (2 * (T - s_idx))
    w_v = (1 - args.beta2) * args.beta2 ** (T - s_idx)
    pred = {}
    for method in METHODS:
        if method in UNBIASED:
            V = np.array([exact_prediction(method, stream[s], deltas[s], qmax) for s in range(T)])
            pred[method] = {
                "first_moment_mse": float(np.sum(w_m * V)),
                "second_moment_signed_excess": float(np.sum(w_v * V)),
                "adam_direction_sq_error": float("nan"),
            }
        else:
            pred[method] = {k: float("nan") for k in
                            ("first_moment_mse", "second_moment_signed_excess",
                             "adam_direction_sq_error")}

    # ---- replay ----
    rows = []
    t0 = time.time()
    for seed in range(args.seeds):
        for mi, method in enumerate(METHODS):
            rng = np.random.default_rng([1000 + seed, mi])
            res = run_quantized(method, stream, deltas, qmax, ref, args, rng, user_strat)
            rows.append({"method": method, "seed": seed, **res})
        if (seed + 1) % max(1, args.seeds // 10) == 0 or seed + 1 == args.seeds:
            print(f"rounding seed {seed + 1}/{args.seeds}  ({time.time() - t0:.1f}s)")

    with (out / "raw_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- summary ----
    metrics = ["first_moment_mse", "second_moment_signed_excess", "adam_direction_sq_error"]
    data = {m: {k: np.array([r[k] for r in rows if r["method"] == m]) for k in metrics}
            for m in METHODS}
    boot_rng = np.random.default_rng(777)

    summary_rows = []
    print("\n" + "=" * 100)
    for k in metrics:
        print(f"\n{k}")
        print(f"  {'method':6s} {'mean':>12s} {'95% CI':>26s} {'exact pred':>12s} {'pred in CI':>11s}"
              f" {'ratio to SR [95% boot CI]':>32s}")
        for method in METHODS:
            x = data[method][k]
            mean, half = mean_ci(x)
            p = pred[method][k]
            inside = (not np.isnan(p)) and (mean - half <= p <= mean + half)
            ratio, lo, hi = bootstrap_ratio(x, data["SR"][k], args.boot, boot_rng) \
                if np.all(data["SR"][k] != 0) else (float("nan"),) * 3
            print(f"  {method:6s} {mean:12.6g} [{mean - half:11.6g},{mean + half:11.6g}] "
                  f"{p:12.6g} {str(inside) if not np.isnan(p) else '-':>11s} "
                  f"{ratio:10.4f} [{lo:.4f}, {hi:.4f}]")
            summary_rows.append({
                "metric": k, "method": method, "mean": mean,
                "ci95_low": mean - half, "ci95_high": mean + half,
                "exact_prediction": p, "prediction_inside_ci": inside,
                "ratio_to_SR": ratio, "ratio_boot_low": lo, "ratio_boot_high": hi,
            })
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # ---- Fig. 1(c) ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fm = [r for r in summary_rows if r["metric"] == "first_moment_mse"]
        ratios = [r["ratio_to_SR"] for r in fm]
        lo = [r["ratio_to_SR"] - r["ratio_boot_low"] for r in fm]
        hi = [r["ratio_boot_high"] - r["ratio_to_SR"] for r in fm]
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(METHODS, ratios, yerr=[lo, hi], capsize=3,
               color=["#bbbbbb", "#dddddd", "#cccccc", "#444444", "#eeeeee"], edgecolor="black")
        ax.axhline(1.0, ls="--", color="gray", lw=1)
        ax.set_yscale("log")
        ax.set_ylabel("First-moment MSE / SR")
        ax.set_title("(c) Moment replay")
        fig.tight_layout()
        fig.savefig(out / "fig_moment_replay.png", dpi=200)
        print("\nSaved fig_moment_replay.png")
    except Exception as e:  # noqa: BLE001
        print(f"\nSkipping plot ({e}).")

    print(f"\nAll outputs in {out}")


if __name__ == "__main__":
    main()
