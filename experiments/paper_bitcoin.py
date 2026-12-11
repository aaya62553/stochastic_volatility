import argparse
import os
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

from sv_spline.data import get_y, load_data, split_data
from sv_spline.diagnostics import acceptance_rates_summary, pmmh_summary, posterior_params
from sv_spline.models import BasicSV, SemiparametricSV
from sv_spline.pmmh import run_pmmh
from sv_spline.proposals import Composite, GProposal, RandomWalk
from sv_spline.spline import knots_gen

DATA_PATH = "data/btc-usd-max.csv"
SPLIT_DATE = "2021-01-01"
OOS_END_DATE = "2021-01-12"
RETURN_COL = "Log Returns"
K = 6
LAM = 0.01


def _plot_fig2_mh_and_slope(basic_model, semi_model, post_b, post_s, h_b, h_s, save_path):
    mh_b = basic_model.transition(post_b)
    mh_s = semi_model.transition(post_s)
    grid = np.linspace(
        min(np.quantile(h_b, 0.01), np.quantile(h_s, 0.01)),
        max(np.quantile(h_b, 0.99), np.quantile(h_s, 0.99)),
        100,
    )
    slope_grid, slope_s = mh_s.spline_derivative()
    slope_b = np.full_like(slope_grid, post_b["phi"], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(grid, mh_b(grid), label="Basic SV", color="green")
    axes[0].plot(grid, mh_s(grid), label="Semiparametric SV", color="orange")
    axes[0].set_title(r"$m_h(\cdot)$")
    axes[0].set_xlabel("h")
    axes[0].legend()

    axes[1].plot(slope_grid, slope_b, label="Basic SV", color="green")
    axes[1].plot(slope_grid, slope_s, label="Semiparametric SV", color="orange")
    axes[1].set_title(r"Slope of $m_h(\cdot)$")
    axes[1].set_xlabel("h")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def _plot_fig3_volatility(y_train, h_b, h_s, save_path, n_plot=500):
    n_plot = min(n_plot, len(y_train))
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(y_train[:n_plot], linewidth=0.8)
    axes[0].set_ylabel("return")
    axes[0].set_title(f"Bitcoin Daily Returns and Estimated Log-Volatility (first {n_plot} obs)")

    axes[1].plot(h_b[:n_plot], label="Basic SV", color="green", linewidth=0.9, alpha=0.8)
    axes[1].plot(h_s[:n_plot], label="Semiparametric SV", color="orange", linewidth=0.9, alpha=0.8)
    axes[1].set_ylabel("estimated volatility")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def _plot_fig4_filtered_returns(dates, y_train, filtered_s, save_path):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(dates, y_train, linewidth=0.7)
    axes[0].set_ylabel("return")
    axes[0].set_title("Original vs. Filtered Bitcoin Daily Returns (Semiparametric SV)")

    axes[1].plot(dates, filtered_s, linewidth=0.7)
    axes[1].set_ylabel("filtered return")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Reproduce Section 5.1 (Bitcoin) of Wang & Lou (2023)")
    parser.add_argument("--n-warmup", type=int, default=10000, help="Burn-in iterations B (paper: 10000)")
    parser.add_argument("--n-iter", type=int, default=20000, help="MCMC iterations N (paper: 20000)")
    parser.add_argument("--M", type=int, default=1000, help="Number of particles M (paper: 1000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-dir", type=str, default="results/paper_bitcoin/", help="Output directory")
    parser.add_argument("--verbose", action="store_true", help="Print PMMH progress")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    df = load_data(DATA_PATH, scale=1.0)
    train_df, test_df = split_data(df, split_date=SPLIT_DATE)
    test_12_df = test_df[test_df["Date"] <= OOS_END_DATE]

    y = get_y(df, y_col=RETURN_COL)
    y_train = get_y(train_df, y_col=RETURN_COL)
    T_train = len(y_train)
    T_oos_12 = len(test_12_df)

    print(
        f"Bitcoin train (2014-01-01 to < {SPLIT_DATE}): n={T_train}, "
        f"mean={y_train.mean():.5f}, std={y_train.std():.5f}"
    )
    print(f"Out-of-sample 12-day window (to {OOS_END_DATE}): n={T_oos_12}, full OOS: n={len(test_df)}")

    # 1. Basic SV
    basic_model = BasicSV(y=y_train)
    alpha_init = float(y_train.mean())
    mu_init = float(2.0 * np.log((alpha_init - y_train).std()))
    basic_blocks = [
        RandomWalk(
            keys=["alpha", "log_sigma2", "phi", "mu"],
            scale={"alpha": 0.0003, "mu": 0.05, "phi": 0.01, "log_sigma2": 0.05},
        )
    ]
    print("Running PMMH for Basic SV...")
    res_basic = run_pmmh(
        model=basic_model,
        initial_params={"alpha": alpha_init, "log_sigma2": -2.0, "phi": 0.9, "mu": mu_init},
        blocks=basic_blocks,
        n_warmup=args.n_warmup,
        n_iter=args.n_iter,
        M=args.M,
        resampling="multinomial",
        rng=rng,
        verbose=args.verbose,
    )
    post_b = posterior_params(res_basic)
    h_hat_init = basic_model.run_filter(post_b, M=args.M, rng=rng, resampling="multinomial", compute_pit=False)[2]

    # 2. Semiparametric SV
    knots = knots_gen(a=np.quantile(h_hat_init, 0.01), b=np.quantile(h_hat_init, 0.99), n=K)
    g_init = post_b["mu"] * (1.0 - post_b["phi"]) + post_b["phi"] * knots
    initial_std = basic_model.sigma(post_b) / np.sqrt(1.0 - post_b["phi"] ** 2)

    semi_model = SemiparametricSV(
        y=y_train,
        knots=knots,
        lam=LAM,
        initial_mean=post_b["mu"],
        initial_std=initial_std,
    )
    semi_blocks = [
        RandomWalk(keys=["alpha"], scale={"alpha": 0.0003}),
        Composite(
            [
                GProposal(semi_model.K, kernel_width=0.01, sigma_e=0.05),
                RandomWalk(keys=["log_sigma2"], scale={"log_sigma2": 0.05}),
            ]
        ),
    ]
    print("Running PMMH for Semiparametric SV...")
    res_semi = run_pmmh(
        model=semi_model,
        initial_params={"alpha": post_b["alpha"], "log_sigma2": post_b["log_sigma2"], "g": g_init},
        blocks=semi_blocks,
        n_warmup=args.n_warmup,
        n_iter=args.n_iter,
        M=args.M,
        resampling="multinomial",
        rng=rng,
        verbose=args.verbose,
    )
    post_s = posterior_params(res_semi)

    with open(os.path.join(args.save_dir, "paper_bitcoin_results.pkl"), "wb") as f:
        pickle.dump({"df": df, "res_basic": res_basic, "res_semi": res_semi, "knots": knots}, f)

    # Evaluate in-sample and out-of-sample log-likelihoods
    _, inc_b, h_b_full, _ = basic_model.run_filter(
        post_b, M=args.M, rng=np.random.default_rng(args.seed), resampling="multinomial", y=y, compute_pit=False
    )
    _, inc_s, h_s_full, _ = semi_model.run_filter(
        post_s, M=args.M, rng=np.random.default_rng(args.seed), resampling="multinomial", y=y, compute_pit=False
    )

    sigma_b = float(np.mean(np.sqrt(np.exp(res_basic["params_history"]["log_sigma2"][args.n_warmup:]))))
    sigma_s = float(np.mean(np.sqrt(np.exp(res_semi["params_history"]["log_sigma2"][args.n_warmup:]))))

    table3 = pd.DataFrame(
        {
            "Metric": [
                "alpha",
                "sigma",
                "In-sample Log-Likelihood",
                f"Out-of-sample Log-Likelihood ({T_oos_12}d)",
                f"Out-of-sample Log-Likelihood (full {len(test_df)}d)",
            ],
            "Basic SV model": [
                float(post_b["alpha"]),
                sigma_b,
                float(np.sum(inc_b[:T_train])),
                float(np.sum(inc_b[T_train : T_train + T_oos_12])),
                float(np.sum(inc_b[T_train:])),
            ],
            "Semiparametric SV model": [
                float(post_s["alpha"]),
                sigma_s,
                float(np.sum(inc_s[:T_train])),
                float(np.sum(inc_s[T_train : T_train + T_oos_12])),
                float(np.sum(inc_s[T_train:])),
            ],
        }
    )
    table3.to_csv(os.path.join(args.save_dir, "table3_bitcoin.csv"), index=False)

    # Table 4: Ljung-Box Q^2(5) and Q^2(10) on original vs filtered returns
    h_b_train = h_b_full[:T_train]
    h_s_train = h_s_full[:T_train]
    filtered_b = (y_train - post_b["alpha"]) / np.exp(0.5 * h_b_train)
    filtered_s = (y_train - post_s["alpha"]) / np.exp(0.5 * h_s_train)

    lb_orig = acorr_ljungbox(y_train**2, lags=[5, 10], return_df=True)
    lb_b = acorr_ljungbox(filtered_b**2, lags=[5, 10], return_df=True)
    lb_s = acorr_ljungbox(filtered_s**2, lags=[5, 10], return_df=True)

    table4 = pd.DataFrame(
        {
            "Statistics": ["Q^2(5)", "Q^2(10)"],
            "Original data": lb_orig["lb_stat"].values,
            "Basic SV model": lb_b["lb_stat"].values,
            "Semiparametric SV model": lb_s["lb_stat"].values,
        }
    )
    table4.to_csv(os.path.join(args.save_dir, "table4_ljungbox.csv"), index=False)

    # Figures 2, 3, 4
    _plot_fig2_mh_and_slope(
        basic_model, semi_model, post_b, post_s, h_b_train, h_s_train,
        os.path.join(args.save_dir, "fig2_mh_and_slope.png"),
    )
    _plot_fig3_volatility(
        y_train, h_b_train, h_s_train,
        os.path.join(args.save_dir, "fig3_volatility.png"),
    )
    _plot_fig4_filtered_returns(
        train_df["Date"], y_train, filtered_s,
        os.path.join(args.save_dir, "fig4_filtered_returns.png"),
    )

    print("\n=== Table 3: Bitcoin Estimation Results ===")
    print(table3.to_string(index=False))
    print("\n=== Table 4: Ljung-Box Q^2 Statistics ===")
    print(table4.to_string(index=False))
    print("\nBasic SV summary:\n", pmmh_summary(res_basic))
    print("Basic SV acceptance:\n", acceptance_rates_summary(res_basic))
    print("\nSemiparametric SV summary:\n", pmmh_summary(res_semi))
    print("Semiparametric SV acceptance:\n", acceptance_rates_summary(res_semi))


if __name__ == "__main__":
    main()
