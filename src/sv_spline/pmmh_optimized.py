from concurrent.futures import ProcessPoolExecutor
import math
import numpy as np
from tqdm import tqdm

from .models_optimized import SVModel


def run_pmmh(
    model: SVModel,
    initial_params,
    blocks,
    n_warmup,
    n_iter,
    M,
    resampling="multinomial",
    rng=None,
    verbose=False,
):
    if rng is None:
        rng = np.random.default_rng()

    params = {
        k: (np.array(v, dtype=np.float64, copy=True) if isinstance(v, np.ndarray) else float(v))
        for k, v in initial_params.items()
    }
    total_iters = n_warmup + n_iter
    n_blocks = len(blocks)
    acceptance_counts = [0] * n_blocks

    # Pre-allocate history arrays
    params_history = {}
    for key, value in params.items():
        arr_val = np.asarray(value, dtype=np.float64)
        params_history[key] = np.empty((total_iters,) + arr_val.shape, dtype=np.float64)
    ll_history = np.empty(total_iters, dtype=np.float64)

    # Cache y_centered across blocks when alpha/beta remain unchanged
    cached_alpha = params.get("alpha")
    cached_beta = params.get("beta")
    cached_y_centered = model.compute_y_centered(params)

    log_prior = model.log_prior(params)
    if log_prior == -np.inf:
        raise ValueError("Initial parameters have zero prior probability. Please choose different initial parameters.")
    log_likelihood = model.log_likelihood(params, M, rng, resampling=resampling, y_centered=cached_y_centered)
    if log_likelihood == -np.inf:
        raise ValueError("Initial parameters have zero likelihood. Please choose different initial parameters.")
    if verbose:
        print("Initial log probability:", log_prior + log_likelihood)

    inv_n_iter = 1.0 / n_iter if n_iter > 0 else 0.0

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
            if cand_alpha == cached_alpha and cand_beta == cached_beta:
                cand_y_centered = cached_y_centered
            else:
                cand_y_centered = model.compute_y_centered(candidate)

            log_likelihood_candidate = model.log_likelihood(
                candidate, M, rng, resampling=resampling, y_centered=cand_y_centered
            )
            log_ratio = (
                (log_prior_candidate + log_likelihood_candidate)
                - (log_prior + log_likelihood)
                + block.log_q_ratio(params, candidate)
            )
            if math.log(rng.random()) < log_ratio:
                log_prior = log_prior_candidate
                log_likelihood = log_likelihood_candidate
                params = candidate
                cached_alpha = cand_alpha
                cached_beta = cand_beta
                cached_y_centered = cand_y_centered
                if it >= n_warmup:
                    acceptance_counts[idx] += 1
                if it < n_warmup:
                    block.adapt(params, True)
            else:
                if it < n_warmup:
                    block.adapt(params, False)

        if verbose and (it + 1) % 500 == 0:
            rates = {i: acceptance_counts[i] * inv_n_iter for i in range(n_blocks)}
            print(
                f"Iteration {it + 1}/{total_iters}, "
                f"Log probability: {log_prior + log_likelihood}, "
                f"Acceptance rates: {rates}"
            )

        for key in params_history:
            params_history[key][it] = params[key]
        ll_history[it] = log_likelihood

    acceptance_rates = {i: acceptance_counts[i] * inv_n_iter for i in range(n_blocks)}
    return {
        "params_history": params_history,
        "ll_history": ll_history,
        "acceptance_rates": acceptance_rates,
        "n_warmup": n_warmup,
        "n_iter": n_iter,
        "model": model,
    }


def _run_chain_worker(args):
    model, initial_params, blocks, n_warmup, n_iter, M, resampling, seed = args
    return run_pmmh(
        model=model,
        initial_params=initial_params,
        blocks=blocks,
        n_warmup=n_warmup,
        n_iter=n_iter,
        M=M,
        resampling=resampling,
        rng=np.random.default_rng(seed),
        verbose=False,
    )


def run_pmmh_parallel(
    model: SVModel,
    initial_params,
    blocks,
    n_warmup,
    n_iter,
    M,
    n_chains=4,
    resampling="multinomial",
    seeds=None,
):
    """Run multiple independent PMMH chains across CPU cores."""
    if seeds is None:
        seeds = list(range(n_chains))
    tasks = [
        (model, initial_params, blocks, n_warmup, n_iter, M, resampling, seed)
        for seed in seeds
    ]
    with ProcessPoolExecutor(max_workers=n_chains) as executor:
        return list(executor.map(_run_chain_worker, tasks))
