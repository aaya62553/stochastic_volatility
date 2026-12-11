# experiments/simulation_assets.py
import matplotlib
matplotlib.use("Agg")            # pas de plt.show() bloquant, les figures sont sauvegardées
import matplotlib.pyplot as plt

import os, sys, pickle
import numpy as np
import pandas as pd
from scipy.stats import norm, kstest
from statsmodels.stats.diagnostic import acorr_ljungbox

from sv_spline.data import split_data, get_y, load_data
from sv_spline.pmmh import run_pmmh
from sv_spline.proposals import RandomWalk, Composite, GProposal
from sv_spline.models import BasicSV, SemiparametricSV
from sv_spline.diagnostics import *
from sv_spline.spline import knots_gen

DATA_PATH = "data/historique_ttf_brent_daily.csv"


def load_asset(csv_path, column, start=None, end=None):
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[["Date", column]].dropna().sort_values("Date")
    if start is not None:
        df = df[df["Date"] >= pd.to_datetime(start)]
    if end is not None:
        df = df[df["Date"] <= pd.to_datetime(end)]
    df = df[df[column] > 0]                      # log impossible sinon
    df["Log Returns"] = np.log(df[column]).diff()
    return df.dropna().reset_index(drop=True)    # reset_index requis par split_data

def load_bitcoin(csv_path, column=None, start=None, end=None):
    df = load_data(csv_path)
    df["Date"] = df["Date"].dt.tz_localize(None)
    if start is not None:
        df = df[df["Date"] >= pd.to_datetime(start)]
    if end is not None:
        df = df[df["Date"] <= pd.to_datetime(end)]
    return df.reset_index(drop=True)

def yearly_report(results, y_full, T_train, dates_test, rng):
    out = predictive_outputs(results, y_full, None, T_train, rng=rng)
    pit = out["pit_test"]
    z = norm.ppf(np.clip(pit, 1e-6, 1 - 1e-6))
    years = pd.DatetimeIndex(dates_test).year
    rows = []
    for yr in np.unique(years):
        m = years == yr
        if m.sum() > 60:
            rows.append(dict(year=yr, n=int(m.sum()), var_z=z[m].var(),
                             ks_p=kstest(pit[m], "uniform").pvalue,
                             lb_z_p=acorr_ljungbox(z[m], lags=[10])["lb_pvalue"].iloc[-1],
                             lb_z2_p=acorr_ljungbox(z[m]**2, lags=[10])["lb_pvalue"].iloc[-1]))
    return pd.DataFrame(rows)


def run_asset_experiment(column, name, start=None, end=None,
                         split_date=None, train_size=0.8, student=False,
                         csv_path=DATA_PATH, loader=load_asset, out_root = "results/assets/", n_warmup=500, n_iter=1000, 
                         M=5000, K=6, lam=0.01, kernel_width=0.01, sigma_e=0.05,
                         seed=42, resampling="systematic", steps=None, alpha_step_semi=0.0003,
                         log_sigma2_step_semi=0.05):
    """
    column     : colonne de l'actif dans le CSV (ex: 'Brent_USD_bbl')
    name       : 'petrole' ou 'gaz' -> dossier results/assets/simulation_<name>[_student]/
    start, end : bornes de dates (None = tout)
    split_date : date de séparation train/test (sinon train_size en proportion)
    student    : True -> erreur d'observation Student-t (paramètre log_nu)
    """
    folder = f"{out_root}simulation_{name}" + ("_student" if student else "") + "/"
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    obs_kw = {"obs": "student"} if student else {}

    # ---------- données ----------
    df = loader(csv_path, column, start, end)
    train_df, test_df = split_data(df, train_size=train_size, split_date=split_date)
    y = get_y(df); y_train = get_y(train_df)
    T_train = len(y_train)
    print(f"[{name}{'_student' if student else ''}] {len(df)} obs, "
          f"train={T_train}, test={len(test_df)}")

    # ---------- basic ----------
    default_steps = {'alpha': 0.0003, 'mu': 0.05, 'phi': 0.01, 'log_sigma2': 0.05}
    steps = {**default_steps, **(steps or {})}
    init = {}
    alpha_init = y_train.mean()
    init = {'alpha': alpha_init, 'log_sigma2': -2.0, 'phi': 0.9,
            'mu': 2 * np.log((alpha_init - y_train).std())}
    if student:
        steps['log_nu'] = 0.15
        init['log_nu'] = np.log(8)

    basic_model = BasicSV(y=y_train, **obs_kw)
    print("PMMH basic...")
    res_basic = run_pmmh(basic_model, init,
                         [RandomWalk(keys=list(steps), scale=steps)],
                         n_warmup, n_iter, M, resampling=resampling, rng=rng, verbose=True)
    post = posterior_params(res_basic)
    h_hat = basic_model.run_filter(post, M=M, rng=rng, resampling=resampling)[2]

    # ---------- semi ----------
    knots = knots_gen(a=np.quantile(h_hat, 0.01), b=np.quantile(h_hat, 0.99), n=K)
    semi_model = SemiparametricSV(
        y=y_train, knots=knots, lam=lam, initial_mean=post['mu'],
        initial_std=basic_model.sigma(post) / np.sqrt(1 - post['phi']**2), **obs_kw)
    init_semi = {'alpha': post['alpha'], 'log_sigma2': post['log_sigma2'],
                 'g': post['mu'] * (1 - post['phi']) + post['phi'] * knots}
    comp = [GProposal(semi_model.K, kernel_width=kernel_width, sigma_e=sigma_e),
            RandomWalk(keys=['log_sigma2'], scale={'log_sigma2': log_sigma2_step_semi})]
    if student:
        init_semi['log_nu'] = post['log_nu']
        comp.append(RandomWalk(keys=['log_nu'], scale={'log_nu': 0.15}))
    blocks_semi = [RandomWalk(keys=['alpha'], scale={'alpha': alpha_step_semi}), Composite(comp)]

    print("PMMH semi...")
    res_semi = run_pmmh(semi_model, init_semi, blocks_semi,
                        n_warmup, n_iter, M, resampling=resampling, rng=rng, verbose=True)

    # ---------- sauvegarde brute ----------
    with open(folder + "results.pkl", "wb") as f:
        pickle.dump({"df": df, "res_basic": res_basic, "res_semi": res_semi,
                     "config": dict(column=column, start=start, end=end,
                                    split_date=split_date, train_size=train_size,
                                    student=student, n_warmup=n_warmup, n_iter=n_iter,
                                    M=M, K=K, lam=lam, knots=knots,
                                    kernel_width=kernel_width, sigma_e=sigma_e,
                                    seed=seed)}, f)

    # ---------- CSV ----------
    for tag, res in [("basic", res_basic), ("semi", res_semi)]:
        pmmh_summary(res).to_csv(folder + f"summary_{tag}.csv", index=False)
        acceptance_rates_summary(res).to_csv(folder + f"acceptance_{tag}.csv", index=False)
        pd.Series({k: np.asarray(v).tolist() for k, v in posterior_params(res).items()}
                  ).to_csv(folder + f"posterior_mean_{tag}.csv", header=["value"])

    oos = compare_oos(res_basic, res_semi, y_full=y, x_full=None, T_train=T_train, seed=seed)
    oos.to_csv(folder + "oos_comparison.csv", index=False)
    print(oos.round(4).to_string())

    dates_test = test_df["Date"].values
    for tag, res in [("basic", res_basic), ("semi", res_semi)]:
        t = yearly_report(res, y, T_train, dates_test, np.random.default_rng(0))
        t.insert(0, "model", tag)
        t.to_csv(folder + f"yearly_{tag}.csv", index=False)

    # ---------- figures ----------
    for tag, res in [("basic", res_basic), ("semi", res_semi)]:
        plot_data(res, y=y_train, save_path=folder + f"data_{tag}.png"); plt.close("all")
        plot_trace(res, save_path=folder + f"trace_{tag}.png"); plt.close("all")
        out = predictive_outputs(res, y, None, T_train, rng=np.random.default_rng(seed))
        plot_pit(out["pit_test"], save_path=folder + f"pit_{tag}.png"); plt.close("all")
        lb, lb2 = ljungbox(out["pit_test"], lags=[5, 10])
        lb.to_csv(folder + f"ljungbox_{tag}.csv"); lb2.to_csv(folder + f"ljungbox_sq_{tag}.csv")
    compare_plot_mh(res_basic, res_semi, mh_true=None, rng=rng,
                    save_path=folder + "compare_mh.png"); plt.close("all")
    plot_mh_band(res_semi, rng=rng, save_path=folder + "mh_band_semi.png"); plt.close("all")

    return res_basic, res_semi, oos


# ---------- les 4 configurations ----------
CONFIGS = {
    "petrole":        dict(column="Brent_USD_bbl", name="petrole", student=False,
                           start="2010-01-04", end="2026-12-04", split_date="2022-01-01"),
    "petrole_student": dict(column="Brent_USD_bbl", name="petrole", student=True,
                           start="2010-01-04", end="2026-12-04", split_date="2022-01-01"),
    "gaz":            dict(column="TTF_EUR_MWh", name="gaz", student=False,
                           start="2017-10-23", end="2026-12-04", split_date="2023-01-01"),
    "gaz_student":    dict(column="TTF_EUR_MWh", name="gaz", student=True,
                           start="2017-10-23", end="2026-12-04", split_date="2023-01-01"),
    "btc":            dict(column="price", name="btc", student=False, csv_path="data/btc-usd-max.csv",
                        loader=load_bitcoin, start="2014-01-01", end=None, split_date="2021-01-01"),
    "btc_student":    dict(column="price", name="btc", student=True,  csv_path="data/btc-usd-max.csv",
                        loader=load_bitcoin, start="2014-01-01", end=None, split_date="2021-01-01"),


    "petrole1":        dict(column="Brent_USD_bbl", name="petrole", student=False,
                            out_root="results/assets1/", M=2500, n_warmup=3000, n_iter=5000,
                           start="2010-01-04", end="2026-12-04", split_date="2022-01-01"),
    "petrole_student1": dict(column="Brent_USD_bbl", name="petrole", student=True,
                            out_root="results/assets1/", M=2500, n_warmup=3000, n_iter=5000,
                           start="2010-01-04", end="2026-12-04", split_date="2022-01-01"),
    "gaz1":            dict(column="TTF_EUR_MWh", name="gaz", student=False,
                            out_root="results/assets1/", M=2500, n_warmup=3000, n_iter=5000,
                           start="2017-10-23", end="2026-12-04", split_date="2023-01-01"),
    "gaz_student1":    dict(column="TTF_EUR_MWh", name="gaz", student=True,
                            out_root="results/assets1/", M=2500, n_warmup=3000, n_iter=5000,
                           start="2017-10-23", end="2026-12-04", split_date="2023-01-01"),
    "btc1":            dict(column="price", name="btc", student=False, csv_path="data/btc-usd-max.csv",
                            out_root="results/assets1/", M=2500, n_warmup=3000, n_iter=5000,
                        loader=load_bitcoin, start="2014-01-01", end=None, split_date="2021-01-01"),
    "btc_student1":    dict(column="price", name="btc", student=True,  csv_path="data/btc-usd-max.csv",
                            out_root="results/assets1/", M=2500, n_warmup=3000, n_iter=5000,
                        loader=load_bitcoin, start="2014-01-01", end=None, split_date="2021-01-01"),
}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(CONFIGS)       # ex: python experiments/simulation_assets.py gaz
    for key in wanted:
        run_asset_experiment(**CONFIGS[key])