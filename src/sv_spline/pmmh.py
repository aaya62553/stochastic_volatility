import math
import numpy as np
from tqdm import tqdm

from .models import SVModel
from .filter import _init_noise_nb, _propose_noise_nb


def run_pmmh(model: SVModel, initial_params, blocks, n_warmup, n_iter, M,
             resampling="multinomial", rng=None, verbose=False, rho=0.0):
    if rng is None:
        rng = np.random.default_rng()
    use_corr = rho > 0.0
    if use_corr and resampling != "systematic":
        raise ValueError("Correlated PMMH requires resampling='systematic'.")

    params = initial_params.copy()
    total_iters = n_warmup + n_iter
    acceptance_rates = {i: 0.0 for i in range(len(blocks))}
    params_history = {
        key: np.empty((total_iters,) + np.asarray(value).shape, dtype=np.float64)
        for key, value in params.items()
    }
    ll_history = np.empty(total_iters, dtype=np.float64)

    cached_alpha = params.get("alpha")
    cached_beta = params.get("beta")
    cached_y_centered = model.compute_y_centered(params)

    log_prior = model.log_prior(params)
    if log_prior == -np.inf:
        raise ValueError("Initial parameters have zero prior probability. Please choose different initial parameters.")

    if use_corr:
        T = len(cached_y_centered)
        u_init, u_trans, u_res = _init_noise_nb(T, M, int(rng.integers(0, 2**31 - 1)))
        c_init = np.empty_like(u_init)
        c_trans = np.empty_like(u_trans)
        c_res = np.empty_like(u_res)
        log_likelihood = model.log_likelihood(
            params, M, rng, resampling=resampling, y_centered=cached_y_centered,
            noise=(u_init, u_trans, u_res),
        )
    else:
        log_likelihood = model.log_likelihood(
            params, M, rng, resampling=resampling, y_centered=cached_y_centered,
        )

    if log_likelihood == -np.inf:
        raise ValueError("Initial parameters have zero likelihood. Please choose different initial parameters.")
    if verbose:
        print("Initial log probability:", log_prior + log_likelihood)

    inv_n_iter = 1.0 / n_iter
    for it in tqdm(range(total_iters), desc="PMMH"):
        for idx, block in enumerate(blocks):
            candidate = block.propose(params, rng)
            log_prior_candidate = model.log_prior(candidate)
            if log_prior_candidate == -np.inf:
                if it < n_warmup:
                    block.adapt(params, False)
                continue

            cand_alpha = candidate.get("alpha")
            cand_beta = candidate.get("beta")
            cand_y_centered = (
                cached_y_centered
                if (cand_alpha == cached_alpha and cand_beta == cached_beta)
                else model.compute_y_centered(candidate)
            )

            if use_corr:
                _propose_noise_nb(
                    u_init, u_trans, u_res, c_init, c_trans, c_res,
                    float(rho), int(rng.integers(0, 2**31 - 1)),
                )
                log_likelihood_candidate = model.log_likelihood(
                    candidate, M, rng, resampling=resampling, y_centered=cand_y_centered,
                    noise=(c_init, c_trans, c_res),
                )
            else:
                log_likelihood_candidate = model.log_likelihood(
                    candidate, M, rng, resampling=resampling, y_centered=cand_y_centered,
                )

            log_ratio = (log_prior_candidate + log_likelihood_candidate) - (log_prior + log_likelihood) + block.log_q_ratio(params, candidate)
            if math.log(rng.random()) < log_ratio:
                log_prior = log_prior_candidate
                log_likelihood = log_likelihood_candidate
                params = candidate
                cached_alpha = cand_alpha
                cached_beta = cand_beta
                cached_y_centered = cand_y_centered
                if use_corr:
                    u_init, c_init = c_init, u_init
                    u_trans, c_trans = c_trans, u_trans
                    u_res, c_res = c_res, u_res
                if it >= n_warmup:
                    acceptance_rates[idx] += inv_n_iter
                if it < n_warmup:
                    block.adapt(params, True)
            else:
                if it < n_warmup:
                    block.adapt(params, False)

        if verbose and (it + 1) % 500 == 0:
            print(f"Iteration {it + 1}/{total_iters}, Log probability: {log_prior + log_likelihood}, Acceptance rates: {acceptance_rates}")
        for key in params_history:
            params_history[key][it] = params[key]
        ll_history[it] = log_likelihood

    return {
        "params_history": params_history,
        "ll_history": ll_history,
        "acceptance_rates": acceptance_rates,
        "n_warmup": n_warmup,
        "n_iter": n_iter,
        "model": model,
    }