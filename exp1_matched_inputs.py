"""
Experiment 1: Matched-input quantization error
==============================================

Reproduces the "Matched inputs" experiment of the paper
"Balanced Stochastic Rounding for Gradient Averaging".

Setup (from the paper)
----------------------
* Inputs: G[w, j] = a[j] + H * Z[w, j],  a, Z ~ N(0, 1) iid.
* d = 128, W in {2,4,8,16,32}, b in {2,4,8}, H in {0, 0.1, 1}
* 20 seeds, 16 tensors per seed
* 5 methods: RTN, SR, CQ*, STRAT, CRN
  -> 5 * 5 * 3 * 3 * 20 * 16 = 72,000 quantized tensors
* Grid (per tensor, shared by all workers):
      qmax  = 2^(b-1) - 1
      Delta = max( max_{w,j}|G| / qmax , 1e-12 )
  allowed codes -qmax..qmax. All maths in float64.
* Recorded: squared aggregate error ||eps||^2, normalized error
  ||eps||^2 / (d * Delta^2), and the exact conditional predictions.
* Scalar examples (Table I): 100,000 draws per method (20,000 for pivotal)
  with marginal and balanced-count checks.

Usage
-----
    python exp1_matched_inputs.py                 # full experiment
    python exp1_matched_inputs.py --quick         # small smoke test
    python exp1_matched_inputs.py                       # STRAT = your
        # quantize_strat_fractional_protocol (default; needs torch +
        # torchvision, and strat_fractional_protocol.py in the same folder)
    python exp1_matched_inputs.py --strat-impl user     # your quantize_strat
    python exp1_matched_inputs.py --strat-impl numpy    # built-in NumPy STRAT

Outputs (in --out-dir, default ./exp1_results):
    raw_results.csv        one row per (method, W, b, H, seed, tensor)
    summary_by_config.csv  mean +- 95% CI over seeds, per configuration
    strat_vs_sr.csv        % reduction of STRAT vs SR per (W, b, H)
    scalar_checks.csv      scalar example checks
    fig_matched_h0.png / fig_matched_h1.png  (needs matplotlib)
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

METHODS = ["RTN", "SR", "CQ*", "STRAT", "CRN"]
W_LIST = [2, 4, 8, 16, 32]
B_LIST = [2, 4, 8]
H_LIST = [0.0, 0.1, 1.0]
D = 128


# ---------------------------------------------------------------------------
# Rounding decisions B in {0,1}, given fractional parts p of shape (W, d)
# ---------------------------------------------------------------------------

def b_sr(p, rng):
    """Independent stochastic rounding."""
    return (rng.random(p.shape) < p).astype(np.float64)


def b_crn(p, rng):
    """Common random numbers: one shared U per coordinate."""
    u = rng.random(p.shape[1])
    return (u[None, :] < p).astype(np.float64)


def b_strat(p, rng):
    """
    STRAT: fresh random worker order per coordinate, prefix sums C_i,
    one shared U per coordinate, B_i = floor(C_i+U) - floor(C_{i-1}+U).
    """
    W, d = p.shape
    order = np.argsort(rng.random((W, d)), axis=0)
    p_perm = np.take_along_axis(p, order, axis=0)
    c = np.cumsum(p_perm, axis=0)
    c_prev = np.vstack([np.zeros((1, d)), c[:-1]])
    u = rng.random(d)[None, :]
    b_perm = np.floor(c + u) - np.floor(c_prev + u)
    b = np.empty_like(b_perm)
    np.put_along_axis(b, order, b_perm, axis=0)
    return b


def b_cq(p, rng):
    """
    Same-grid correlated-threshold baseline (adapted from Suresh et al.):
    random permutation pi of strata {0..W-1} per coordinate,
    B_i = 1{(pi_i + V_i)/W < p_i}, V_i ~ U[0,1) iid.
    """
    W, d = p.shape
    ranks = np.argsort(np.argsort(rng.random((W, d)), axis=0), axis=0)
    v = rng.random((W, d))
    return (((ranks + v) / W) < p).astype(np.float64)


def b_pivotal_1d(p, rng):
    """Pairwise pivotal rounding of a single probability vector p (1-D)."""
    p = np.array(p, dtype=np.float64)
    eps = 1e-12
    frac = [i for i in range(len(p)) if eps < p[i] < 1 - eps]
    while len(frac) >= 2:
        i, j = frac[0], frac[1]
        s = p[i] + p[j]
        if s < 1:
            if rng.random() < p[i] / s:
                p[i], p[j] = s, 0.0
            else:
                p[i], p[j] = 0.0, s
        else:
            if rng.random() < (1 - p[j]) / (2 - s):
                p[i], p[j] = 1.0, s - 1
            else:
                p[i], p[j] = s - 1, 1.0
        frac = [k for k in frac if eps < p[k] < 1 - eps]
    if frac:
        k = frac[0]
        p[k] = 1.0 if rng.random() < p[k] else 0.0
    return np.round(p)


BIT_RULES = {"SR": b_sr, "CRN": b_crn, "STRAT": b_strat, "CQ*": b_cq}


# ---------------------------------------------------------------------------
# Optional: use the user's own STRAT implementation (torch)
# ---------------------------------------------------------------------------

def make_user_strat(impl="fractional"):
    """
    Wrap one of the user's STRAT functions from strat_fractional_protocol.py.
      impl="fractional" -> quantize_strat_fractional_protocol
                           (returns (quantized, scale, communication))
      impl="user"       -> quantize_strat (returns quantized)
    """
    try:
        import torch
        import strat_fractional_protocol as sfp
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "Could not import strat_fractional_protocol.py "
            f"({e}). Put that file next to this one and install torch/torchvision."
        )

    last_comm = {}

    def run(G, delta, qmax, rng):
        seed = int(rng.integers(0, 2**31 - 1))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        worker_grads = [[torch.from_numpy(G[w].copy())] for w in range(G.shape[0])]
        if impl == "fractional":
            # NOTE: this function recomputes its own scale from the max |g|
            # (identical to our delta) and works internally in float32/int32.
            q, _scale, comm = sfp.quantize_strat_fractional_protocol(
                worker_grads, delta, qmax, gen
            )
            last_comm.update(comm)
        else:
            q = sfp.quantize_strat(worker_grads, delta, qmax, gen)
        return np.stack([q[w][0].numpy() for w in range(G.shape[0])],
                        axis=0).astype(np.float64)

    run.last_comm = last_comm
    return run


# ---------------------------------------------------------------------------
# Quantization on the shared grid + exact predictions
# ---------------------------------------------------------------------------

def shared_grid(G, bits):
    qmax = 2 ** (bits - 1) - 1
    delta = max(np.abs(G).max() / qmax, 1e-12)
    return delta, qmax


def quantize(method, G, delta, qmax, rng, user_strat=None):
    """Return quantized tensor Q (W, d) in original units."""
    if method == "STRAT" and user_strat is not None:
        return user_strat(G, delta, qmax, rng)
    z = np.clip(G / delta, -qmax, qmax)
    if method == "RTN":
        return np.rint(z) * delta  # ties to even
    lower = np.floor(z)
    p = z - lower
    B = BIT_RULES[method](p, rng)
    return (lower + B) * delta


def exact_prediction(method, G, delta, qmax):
    """
    Exact conditional expected squared aggregate error ||eps||^2 given G.
    RTN is deterministic (its realised error); CQ* has no closed form here (NaN).
    """
    W, d = G.shape
    z = np.clip(G / delta, -qmax, qmax)
    p = z - np.floor(z)
    if method == "SR":
        return delta**2 / W**2 * np.sum(p * (1 - p))
    if method == "STRAT":
        s = p.sum(axis=0)
        r = s - np.floor(s)
        return delta**2 / W**2 * np.sum(r * (1 - r))
    if method == "CRN":
        pi = p[:, None, :]
        pj = p[None, :, :]
        var_n = np.minimum(pi, pj) - pi * pj  # (W, W, d)
        return delta**2 / W**2 * var_n.sum()
    if method == "RTN":
        q = np.rint(z) * delta
        return float(np.sum((q.mean(0) - G.mean(0)) ** 2))
    return float("nan")


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def t_crit(n):
    try:
        from scipy import stats
        return float(stats.t.ppf(0.975, n - 1))
    except Exception:  # noqa: BLE001
        table = {2: 12.706, 5: 2.776, 10: 2.262, 20: 2.093, 30: 2.045}
        return table.get(n, 1.96)


def run_matched(args, user_strat):
    rows = []
    n_total = len(W_LIST) * len(B_LIST) * len(H_LIST) * args.seeds * args.tensors * len(METHODS)
    done = 0
    t0 = time.time()
    for seed in range(args.seeds):
        for W in W_LIST:
            for hi, H in enumerate(H_LIST):
                for t in range(args.tensors):
                    # data stream (independent of rounding streams)
                    drng = np.random.default_rng([seed, 0, W, hi, t])
                    a = drng.standard_normal(D)
                    Z = drng.standard_normal((W, D))
                    G = a[None, :] + H * Z
                    g_mean = G.mean(axis=0)
                    for bi, bits in enumerate(B_LIST):
                        delta, qmax = shared_grid(G, bits)
                        for mi, method in enumerate(METHODS):
                            rrng = np.random.default_rng([seed, 1, W, hi, t, bi, mi])
                            Q = quantize(method, G, delta, qmax, rrng, user_strat)
                            eps = Q.mean(axis=0) - g_mean
                            sq = float(np.sum(eps**2))
                            pred = exact_prediction(method, G, delta, qmax)
                            rows.append({
                                "method": method, "W": W, "bits": bits, "H": H,
                                "seed": seed, "tensor": t, "delta": delta,
                                "sq_error": sq,
                                "norm_error": sq / (D * delta**2),
                                "pred_sq_error": pred,
                                "pred_norm_error": pred / (D * delta**2),
                            })
                            done += 1
        print(f"seed {seed + 1}/{args.seeds} done  "
              f"({done}/{n_total} quantizations, {time.time() - t0:.1f}s)")
    return rows


def summarize(rows, out_dir):
    # per-seed mean over tensors -> mean and CI across seeds
    from collections import defaultdict
    per_seed = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["method"], r["W"], r["bits"], r["H"])
        per_seed[key][r["seed"]].append((r["norm_error"], r["pred_norm_error"], r["sq_error"]))

    summary = {}
    for key, seeds in per_seed.items():
        norm = np.array([np.mean([x[0] for x in v]) for v in seeds.values()])
        pred = np.array([np.mean([x[1] for x in v]) for v in seeds.values()])
        sq = np.array([np.mean([x[2] for x in v]) for v in seeds.values()])
        n = len(norm)
        half = t_crit(n) * norm.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
        summary[key] = {
            "mean_norm_error": norm.mean(), "ci95_half": half,
            "mean_pred_norm_error": pred.mean(), "mean_sq_error": sq.mean(),
        }

    path = Path(out_dir) / "summary_by_config.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "W", "bits", "H", "mean_norm_error", "ci95_half",
                    "mean_pred_norm_error", "mean_sq_error"])
        for key in sorted(summary):
            s = summary[key]
            w.writerow([*key, s["mean_norm_error"], s["ci95_half"],
                        s["mean_pred_norm_error"], s["mean_sq_error"]])

    # STRAT vs SR, STRAT vs CQ*
    red = []
    path2 = Path(out_dir) / "strat_vs_sr.csv"
    with path2.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["W", "bits", "H", "SR_norm_error", "STRAT_norm_error", "reduction_pct"])
        for W in W_LIST:
            for b in B_LIST:
                for H in H_LIST:
                    sr = summary[("SR", W, b, H)]["mean_norm_error"]
                    st = summary[("STRAT", W, b, H)]["mean_norm_error"]
                    pct = 100 * (1 - st / sr)
                    red.append(pct)
                    w.writerow([W, b, H, sr, st, pct])

    better_sr = sum(r > 0 for r in red)
    print(f"\nSTRAT < SR in {better_sr}/{len(red)} configurations; "
          f"reduction range {min(red):.1f}% to {max(red):.1f}% "
          f"(paper: all 45, 46.4-96.9%)")

    cq_better = cq_total = 0
    for W in W_LIST:
        for b in B_LIST:
            for H in H_LIST:
                if H > 0:
                    cq_total += 1
                    cq_better += (summary[("STRAT", W, b, H)]["mean_norm_error"]
                                  < summary[("CQ*", W, b, H)]["mean_norm_error"])
    print(f"STRAT < CQ* at H>0 in {cq_better}/{cq_total} configurations (paper: 30/30)")

    # prediction check
    dev = []
    for key, s in summary.items():
        if key[0] in ("SR", "STRAT", "CRN") and s["mean_pred_norm_error"] > 0:
            dev.append(abs(s["mean_norm_error"] / s["mean_pred_norm_error"] - 1))
    if dev:
        print(f"Empirical vs exact prediction (SR/STRAT/CRN): "
              f"median rel. deviation {np.median(dev) * 100:.2f}%, max {np.max(dev) * 100:.2f}%")
    return summary


def plot_fig1(summary, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        print("matplotlib not installed - skipping plots.")
        return
    styles = {"RTN": ":v", "SR": "--o", "CQ*": "-.D", "STRAT": "-s", "CRN": ":x"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, H, title in zip(axes, [0.0, 1.0],
                            ["(a) Matched gradients (H=0)", "(b) Heterogeneous (H=1)"]):
        for m in METHODS:
            y = [summary[(m, W, 4, H)]["mean_norm_error"] for W in W_LIST]
            e = [summary[(m, W, 4, H)]["ci95_half"] for W in W_LIST]
            ax.errorbar(W_LIST, y, yerr=e, fmt=styles[m], label=m, capsize=2,
                        lw=2 if m == "STRAT" else 1, markerfacecolor="none")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(W_LIST)
        ax.set_xticklabels(W_LIST)
        ax.set_xlabel("Workers, W")
        ax.set_title(title)
    axes[0].set_ylabel("Normalized MSE")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "fig_matched_4bit.png", dpi=200)
    print("Saved fig_matched_4bit.png")


# ---------------------------------------------------------------------------
# Scalar examples (Table I) with marginal and balanced-count checks
# ---------------------------------------------------------------------------

SCALAR_INPUTS = [(0.4, 0.6), (0.2, 0.5, 0.8), (0.1, 0.1), (0.4, 0.4)]


def scalar_checks(out_dir, draws=100_000, draws_pivotal=20_000):
    print("\nScalar examples (unit spacing, grid = integers)")
    rows = []
    rng = np.random.default_rng(2024)
    for inp in SCALAR_INPUTS:
        p = np.array(inp)
        W = len(p)
        S = p.sum()
        m = np.floor(S)
        r = S - m
        theory = {
            "SR": np.sum(p * (1 - p)) / W**2,
            "STRAT": r * (1 - r) / W**2,
            "CRN": (np.minimum(p[:, None], p[None, :]) - np.outer(p, p)).sum() / W**2,
            "RTN": (np.mean(np.rint(p)) - p.mean()) ** 2,
        }
        for method in ["RTN", "SR", "CQ*", "STRAT", "CRN", "PIVOTAL"]:
            n = draws_pivotal if method == "PIVOTAL" else draws
            if method == "RTN":
                B = np.tile(np.rint(p)[:, None], (1, 1))
                marg = B[:, 0]
                err = np.array([(B[:, 0].mean() - p.mean()) ** 2])
                counts_ok = True
            else:
                if method == "PIVOTAL":
                    B = np.stack([b_pivotal_1d(p, rng) for _ in range(n)], axis=1)
                else:
                    pp = np.tile(p[:, None], (1, n))
                    B = BIT_RULES[method](pp, rng)
                marg = B.mean(axis=1)
                err = (B.mean(axis=0) - p.mean()) ** 2
                N = B.sum(axis=0)
                counts_ok = bool(np.all((N == m) | (N == m + 1)))
            rows.append({
                "inputs": str(inp), "method": method,
                "empirical_mse": float(err.mean()),
                "theory_mse": float(theory.get(method, theory["STRAT"] if method == "PIVOTAL" else np.nan)),
                "max_marginal_dev": float(np.max(np.abs(marg - p))) if method != "RTN" else float("nan"),
                "counts_in_{m,m+1}": counts_ok,
            })
            print(f"  {str(inp):16s} {method:8s} mse={rows[-1]['empirical_mse']:.4f} "
                  f"theory={rows[-1]['theory_mse']:.4f} "
                  f"max|marg-p|={rows[-1]['max_marginal_dev']:.4f} "
                  f"balanced={counts_ok}")
    path = Path(out_dir) / "scalar_checks.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Experiment 1: matched-input quantization error")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--tensors", type=int, default=16)
    ap.add_argument("--out-dir", type=str, default="./exp1_results")
    ap.add_argument("--strat-impl", choices=["fractional", "user", "numpy"],
                    default="fractional",
                    help="STRAT implementation: 'fractional' = your "
                         "quantize_strat_fractional_protocol (default), "
                         "'user' = your quantize_strat, "
                         "'numpy' = built-in float64 NumPy STRAT (no torch needed)")
    ap.add_argument("--skip-scalar", action="store_true")
    ap.add_argument("--quick", action="store_true", help="2 seeds, 2 tensors")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.tensors = 2, 2

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    user_strat = (make_user_strat(args.strat_impl)
                  if args.strat_impl in ("fractional", "user") else None)
    print(f"STRAT implementation: {args.strat_impl}")

    if not args.skip_scalar:
        scalar_checks(args.out_dir,
                      draws=10_000 if args.quick else 100_000,
                      draws_pivotal=2_000 if args.quick else 20_000)

    rows = run_matched(args, user_strat)

    raw = Path(args.out_dir) / "raw_results.csv"
    with raw.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {raw}")

    summary = summarize(rows, args.out_dir)
    plot_fig1(summary, args.out_dir)
    print(f"\nAll outputs in {args.out_dir}")


if __name__ == "__main__":
    main()