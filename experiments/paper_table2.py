import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from sv_spline.diagnostics import imse, posterior_params
from sv_spline.filter import bootstrap_filter
from sv_spline.models import BasicSV, SemiparametricSV
from sv_spline.pmmh import run_pmmh
from sv_spline.proposals import Composite, GProposal, RandomWalk
from sv_spline.simulation import data_generating_process
from sv_spline.spline import knots_gen
from sv_spline.transitions import mh_dgp

T_IN = 1000
T_OUT = 200
TRUE_ALPHA = 0.01
TRUE_BETA = 0.9
TRUE_SIGMA_W = 0.25
TRUE_PHI = 0.7
TRUE_MU = -9.25
M = 1000
K = 6
LAM = 0.01


def _run_one_replication(args):
    rep_idx, n_warmup, n_iter, seed = args
    rng = np.random.default_rng(seed)

    y, h_true, x, mh_true = data_generating_process(
        alpha=TRUE_ALPHA,
        beta=TRUE_BETA,
        sigma_w=TRUE_SIGMA_W,
        phi=TRUE_PHI,
        T=T_IN + T_OUT,
        mu=TRUE_MU,
        rng=rng,
    )
    y_train, x_train = y[:T_IN], x[:T_IN]

    # 1. True DGP baseline
    sigma_h = TRUE_SIGMA_W / np.sqrt(1.0 - TRUE_PHI**2)
    mh_fn = mh_dgp(TRUE_PHI, TRUE_MU, 0.5 * sigma_h)
    _, inc_dgp, h_dgp, _ = bootstrap_filter(
        y - (TRUE_ALPHA + TRUE_BETA * x),
        TRUE_SIGMA_W,
        TRUE_MU,
        sigma_h,
        mh_fn,
        M=M,
        resampling="multinomial",
        rng=rng,
        compute_pit=False,
    )

    # 2. Basic SV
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
        n_warmup=n_warmup,
        n_iter=n_iter,
        M=M,
        resampling="multinomial",
        rng=rng,
        verbose=False,
    )
    post_b = posterior_params(basic_res)
    _, inc_b, h_b, _ = basic_model.run_filter(
        post_b, M=M, rng=rng, resampling="multinomial", y=y, x=x, compute_pit=False
    )
    imse_b = imse(basic_res, mh_true=mh_true, h_true=h_true[:T_IN])

    # 3. Semiparametric SV
    knots = knots_gen(a=np.quantile(h_b[:T_IN], 0.01), b=np.quantile(h_b[:T_IN], 0.99), n=K)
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
        verbose=False,
    )
    post_s = posterior_params(semi_res)
    _, inc_s, h_s, _ = semi_model.run_filter(
        post_s, M=M, rng=rng, resampling="multinomial", y=y, x=x, compute_pit=False
    )
    imse_s = imse(semi_res, mh_true=mh_true, h_true=h_true[:T_IN])

    return {
        "rep": rep_idx,
        "dgp_in_ll": float(np.sum(inc_dgp[:T_IN])),
        "dgp_in_mse": float(np.mean((h_true[:T_IN] - h_dgp[:T_IN]) ** 2)),
        "dgp_out_ll": float(np.sum(inc_dgp[T_IN:])),
        "dgp_out_mse": float(np.mean((h_true[T_IN:] - h_dgp[T_IN:]) ** 2)),
        "basic_alpha": float(post_b["alpha"]),
        "basic_beta": float(post_b["beta"]),
        "basic_sigma": float(np.mean(np.sqrt(np.exp(basic_res["params_history"]["log_sigma2"][n_warmup:])))),
        "basic_imse": float(imse_b),
        "basic_in_ll": float(np.sum(inc_b[:T_IN])),
        "basic_in_mse": float(np.mean((h_true[:T_IN] - h_b[:T_IN]) ** 2)),
        "basic_out_ll": float(np.sum(inc_b[T_IN:])),
        "basic_out_mse": float(np.mean((h_true[T_IN:] - h_b[T_IN:]) ** 2)),
        "semi_alpha": float(post_s["alpha"]),
        "semi_beta": float(post_s["beta"]),
        "semi_sigma": float(np.mean(np.sqrt(np.exp(semi_res["params_history"]["log_sigma2"][n_warmup:])))),
        "semi_imse": float(imse_s),
        "semi_in_ll": float(np.sum(inc_s[:T_IN])),
        "semi_in_mse": float(np.mean((h_true[:T_IN] - h_s[:T_IN]) ** 2)),
        "semi_out_ll": float(np.sum(inc_s[T_IN:])),
        "semi_out_mse": float(np.mean((h_true[T_IN:] - h_s[T_IN:]) ** 2)),
    }


def _summarize_table2(df):
    def stats(col, true_val):
        vals = df[col].values
        return vals.mean(), np.sqrt(np.mean((vals - true_val) ** 2)), vals.std()

    b_a_m, b_a_r, b_a_s = stats("basic_alpha", TRUE_ALPHA)
    s_a_m, s_a_r, s_a_s = stats("semi_alpha", TRUE_ALPHA)
    b_b_m, b_b_r, b_b_s = stats("basic_beta", TRUE_BETA)
    s_b_m, s_b_r, s_b_s = stats("semi_beta", TRUE_BETA)
    b_s_m, b_s_r, b_s_s = stats("basic_sigma", TRUE_SIGMA_W)
    s_s_m, s_s_r, s_s_s = stats("semi_sigma", TRUE_SIGMA_W)

    rows = [
        ("alpha (mean)", TRUE_ALPHA, b_a_m, s_a_m),
        ("alpha [rmse]", 0.0, b_a_r, s_a_r),
        ("alpha [std]", 0.0, b_a_s, s_a_s),
        ("beta (mean)", TRUE_BETA, b_b_m, s_b_m),
        ("beta [rmse]", 0.0, b_b_r, s_b_r),
        ("beta [std]", 0.0, b_b_s, s_b_s),
        ("sigma (mean)", TRUE_SIGMA_W, b_s_m, s_s_m),
        ("sigma [rmse]", 0.0, b_s_r, s_s_r),
        ("sigma [std]", 0.0, b_s_s, s_s_s),
        ("IMSE: mh", 0.0, df["basic_imse"].mean(), df["semi_imse"].mean()),
        ("In-sample Log-Likelihood", df["dgp_in_ll"].mean(), df["basic_in_ll"].mean(), df["semi_in_ll"].mean()),
        ("In-sample MSE: log-vol", df["dgp_in_mse"].mean(), df["basic_in_mse"].mean(), df["semi_in_mse"].mean()),
        ("Out-of-sample Log-Likelihood", df["dgp_out_ll"].mean(), df["basic_out_ll"].mean(), df["semi_out_ll"].mean()),
        ("Out-of-sample MSE: log-vol", df["dgp_out_mse"].mean(), df["basic_out_mse"].mean(), df["semi_out_mse"].mean()),
    ]
    return pd.DataFrame(rows, columns=["Metric", "DGP", "Basic SV model", "Semiparametric SV model"])


def main():
    parser = argparse.ArgumentParser(description="Reproduce Table 2 Monte Carlo study of Wang & Lou (2023)")
    parser.add_argument("--n-reps", type=int, default=100, help="Number of Monte Carlo replications (paper: 100)")
    parser.add_argument("--n-warmup", type=int, default=3000, help="Burn-in iterations B (paper: 3000)")
    parser.add_argument("--n-iter", type=int, default=3000, help="MCMC iterations N (paper: 3000)")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel worker processes")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--save-dir", type=str, default="results/paper_table2/", help="Output directory")
    parser.add_argument("--resume", action="store_true", help="Resume from existing table2_replications.csv")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    rep_csv = os.path.join(args.save_dir, "table2_replications.csv")
    sum_csv = os.path.join(args.save_dir, "table2_summary.csv")

    rows = []
    done_reps = set()
    if args.resume and os.path.exists(rep_csv):
        existing_df = pd.read_csv(rep_csv)
        if not existing_df.empty:
            rows = existing_df.to_dict("records")
            done_reps = set(existing_df["rep"].astype(int))
            print(f"Resuming: {len(done_reps)} replications already saved, {max(0, args.n_reps - len(done_reps))} remaining.")

    tasks = [(r, args.n_warmup, args.n_iter, args.seed + r) for r in range(args.n_reps) if r not in done_reps]

    def _save_progress(row):
        rows.append(row)
        df_out = pd.DataFrame(rows).sort_values("rep").reset_index(drop=True)
        df_out.to_csv(rep_csv, index=False)
        print(f"Completed replication {len(rows)}/{args.n_reps}")

    if tasks:
        if args.n_jobs > 1:
            with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
                futures = [ex.submit(_run_one_replication, task) for task in tasks]
                for fut in as_completed(futures):
                    _save_progress(fut.result())
        else:
            for task in tasks:
                _save_progress(_run_one_replication(task))

    df_all = pd.DataFrame(rows).sort_values("rep").reset_index(drop=True)
    summary_df = _summarize_table2(df_all)
    summary_df.to_csv(sum_csv, index=False)
    print(f"\n=== Table 2 Summary ({len(df_all)} replications) ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
