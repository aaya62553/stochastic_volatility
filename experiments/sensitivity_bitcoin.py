import itertools, pickle, numpy as np, pandas as pd
from sv_spline.data import load_data, split_data, get_y
from sv_spline.pmmh import run_pmmh
from sv_spline.proposals import RandomWalk, Composite, GProposal
from sv_spline.models import SemiparametricSV
from sv_spline.diagnostics import posterior_params, predictive_outputs, ljungbox
from sv_spline.spline import knots_gen
from scipy.stats import kstest

# reuse the basic results from the pickle to initialise
with open("results/simulation_bitcoin/simulation_bitcoin_results.pkl", "rb") as f:
    R = pickle.load(f)
df = R["df"]; split = R["config"]["SPLIT_DATE"]
train_df, test_df = split_data(df, split_date=split)
y = get_y(df, "Log Returns"); y_train = get_y(train_df, "Log Returns")
post_b = posterior_params(R["res_basic"])
h_hat = R["res_basic"]["model"].run_filter(post_b, M=1000, rng=np.random.default_rng(0))[2]

rows = []
for K, lam in itertools.product([4, 6, 8, 12], [0.001, 0.01, 0.1, 1.0]):
    rng = np.random.default_rng(42)
    knots = knots_gen(np.quantile(h_hat, 0.01), np.quantile(h_hat, 0.99), K)
    mu, phi = post_b["mu"], post_b["phi"]
    model = SemiparametricSV(y=y_train, knots=knots, lam=lam, initial_mean=mu,
        initial_std=np.sqrt(np.exp(post_b["log_sigma2"]))/np.sqrt(1-phi**2))
    blocks = [RandomWalk(["alpha"], {"alpha": 0.0003}),
              Composite([GProposal(model.K, 0.01, 0.05),
                         RandomWalk(["log_sigma2"], {"log_sigma2": 0.05})])]
    res = run_pmmh(model, {"alpha": post_b["alpha"], "log_sigma2": post_b["log_sigma2"],
                           "g": mu*(1-phi)+phi*knots},
                   blocks, 500, 1000, 1000, rng=rng)
    out = predictive_outputs(res, y, None, len(y_train), rng=np.random.default_rng(0))
    lb, lb2 = ljungbox(out["pit_test"], lags=[10])
    rows.append(dict(K=K, lam=lam, log_score=out["log_score_test"],
        ks_p=kstest(out["pit_test"], "uniform").pvalue,
        lb_p=lb["lb_pvalue"].iloc[-1], lb_sq_p=lb2["lb_pvalue"].iloc[-1],
        acc_g=res["acceptance_rates"][1]))
    pd.DataFrame(rows).to_csv("results/sensitivity_bitcoin.csv", index=False)