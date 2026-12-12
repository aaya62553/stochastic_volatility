import argparse
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from sv_spline.diagnostics import posterior_params
from sv_spline.filter import bootstrap_filter
from sv_spline.models import BasicSV, SemiparametricSV
from sv_spline.pmmh import run_pmmh
from sv_spline.proposals import Composite, GProposal, RandomWalk
from sv_spline.simulation import data_generating_process
from sv_spline.spline import knots_gen

PHIS = [0.7, 0.8, 0.9, 0.95]
T_IN = 1000
T_OUT = 200
TRUE_ALPHA = 0.01
TRUE_BETA = 0.9
TRUE_SIGMA_W = 0.25
TRUE_MU = -9.25
M = 1000
K = 6
LAM = 0.01


def _eval_true_dgp(y, x, h_true, phi, rng):
    """Evaluate log-likelihood and MSE(log-vol) under the true DGP transition."""
    from sv_spline.transitions import mh_dgp

    sigma_h = TRUE_SIGMA_W / np.sqrt(1.0 - phi**2)
    mh_true = mh_dgp(phi, TRUE_MU, 0.5 * sigma_h)
    y_centered = y - (TRUE_ALPHA + TRUE_BETA * x)
    _, increments, h_hat, _ = bootstrap_filter(
        y_centered,
        TRUE_SIGMA_W,
        TRUE_MU,
        sigma_h,
        mh_true,
        M=M,
        resampling="multinomial",
        rng=rng,
        compute_pit=False,
    )
    return {
        "dgp_in_ll": float(np.sum(increments[:T_IN])),
        "dgp_in_mse": float(np.mean((h_true[:T_IN] - h_hat[:T_IN]) ** 2)),
        "dgp_out_ll": float(np.sum(increments[T_IN:])),
        "dgp_out_mse": float(np.mean((h_true[T_IN:] - h_hat[T_IN:]) ** 2)),
    }


def _run_single_phi(args):
    phi, n_warmup, n_iter, seed, verbose = args
    rng = np.random.default_rng(seed)

    y, h_true, x, _ = data_generating_process(
        alpha=TRUE_ALPHA,
        beta=TRUE_BETA,
        sigma_w=TRUE_SIGMA_W,
        phi=phi,
        T=T_IN + T_OUT,
        mu=TRUE_MU,
        rng=rng,
    )
    y_train, x_train = y[:T_IN], x[:T_IN]

    # 1. True DGP baseline
    dgp_metrics = _eval_true_dgp(y, x, h_true, phi, rng)

    # 2. Quick BasicSV fit to initialize SemiparametricSV knots and starting point
    reg = LinearRegression().fit(x_train.reshape(-1, 1), y_train)
    alpha_init = float(reg.intercept_)
    beta_init = float(reg.coef_[0])
    mu_init = float(2.0 * np.log((x_train * beta_init + alpha_init - y_train).std()))

    basic_model = BasicSV(y=y_train, x=x_train)
    basic_blocks = [
        RandomWalk(
            keys=["alpha", "beta", "log_sigma2", "phi", "mu"],
            scale={"alpha": 0.0003, "beta": 0.01, "mu": 0.05, "phi": 0.01, "log_sigma2": 0.05},
        )
    ]
    basic_res = run_pmmh(
        model=basic_model,
        initial_params={"alpha": alpha_init, "beta": beta_init, "log_sigma2": -2.0, "phi": 0.9, "mu": mu_init},
        blocks=basic_blocks,
        n_warmup=min(500, n_warmup),
        n_iter=min(1000, n_iter),
        M=M,
        resampling="multinomial",
        rng=rng,
        verbose=verbose,
    )
    post_b = posterior_params(basic_res)
    h_hat_init = basic_model.run_filter(post_b, M=M, rng=rng, resampling="multinomial", compute_pit=False)[2]

    # 3. SemiparametricSV with paper settings
    knots = knots_gen(a=np.quantile(h_hat_init, 0.01), b=np.quantile(h_hat_init, 0.99), n=K)
    g_init = post_b["mu"] * (1.0 - post_b["phi"]) + post_b["phi"] * knots
    initial_std = basic_model.sigma(post_b) / np.sqrt(1.0 - post_b["phi"] ** 2)

    semi_model = SemiparametricSV(
        y=y_train,
        knots=knots,
        lam=LAM,
        initial_mean=post_b["mu"],
        initial_std=initial_std,
        x=x_train,
    )
    semi_blocks = [
        RandomWalk(keys=["alpha", "beta"], scale={"alpha": 0.0003, "beta": 0.01}),
        Composite(
            [
                GProposal(semi_model.K, kernel_width=0.01, sigma_e=0.05),
                RandomWalk(keys=["log_sigma2"], scale={"log_sigma2": 0.05}),
            ]
        ),
    ]
    semi_res = run_pmmh(
        model=semi_model,
        initial_params={
            "alpha": post_b["alpha"],
            "beta": post_b["beta"],
            "log_sigma2": post_b["log_sigma2"],
            "g": g_init,
        },
        blocks=semi_blocks,
        n_warmup=n_warmup,
        n_iter=n_iter,
        M=M,
        resampling="multinomial",
        rng=rng,
        verbose=verbose,
    )

    post_s = posterior_params(semi_res)
    _, increments_s, h_hat_s, _ = semi_model.run_filter(
        post_s, M=M, rng=rng, resampling="multinomial", y=y, x=x, compute_pit=False
    )

    return {
        "phi": phi,
        **dgp_metrics,
        "semi_in_ll": float(np.sum(increments_s[:T_IN])),
        "semi_in_mse": float(np.mean((h_true[:T_IN] - h_hat_s[:T_IN]) ** 2)),
        "semi_out_ll": float(np.sum(increments_s[T_IN:])),
        "semi_out_mse": float(np.mean((h_true[T_IN:] - h_hat_s[T_IN:]) ** 2)),
        "acc_block0": semi_res["acceptance_rates"][0],
        "acc_block1": semi_res["acceptance_rates"][1],
    }


def main():
    parser = argparse.ArgumentParser(description="Reproduce Table 1 of Wang & Lou (2023)")
    parser.add_argument("--n-warmup", type=int, default=5000, help="Burn-in iterations B (paper: 5000)")
    parser.add_argument("--n-iter", type=int, default=5000, help="MCMC iterations N (paper: 5000)")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel worker processes across phi values")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--save-dir", type=str, default="results/paper_table1/", help="Output directory")
    parser.add_argument("--verbose", action="store_true", help="Print PMMH progress")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    tasks = [(phi, args.n_warmup, args.n_iter, args.seed + i, args.verbose) for i, phi in enumerate(PHIS)]

    rows = []
    if args.n_jobs > 1:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            for row in ex.map(_run_single_phi, tasks):
                rows.append(row)
                pd.DataFrame(rows).to_csv(os.path.join(args.save_dir, "table1_comparison.csv"), index=False)
    else:
        for task in tasks:
            row = _run_single_phi(task)
            rows.append(row)
            pd.DataFrame(rows).to_csv(os.path.join(args.save_dir, "table1_comparison.csv"), index=False)

    df = pd.DataFrame(rows)
    print("\n=== Table 1 Comparison (Wang & Lou 2023) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
