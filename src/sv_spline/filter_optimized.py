import math
import numpy as np
from numba import njit
from scipy.special import gammaln
from scipy.stats import t as student_t

from .spline_optimized import eval_spline_scalar

_LOG_2PI = math.log(2.0 * math.pi)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)

_DUMMY_KNOTS = np.array([0.0, 1.0], dtype=np.float64)
_DUMMY_COEFF = np.array([0.0], dtype=np.float64)
_DUMMY_RESIDUALS = np.empty((1, 1), dtype=np.float64)


@njit(cache=True)
def _resample_multinomial_nb(particles, weights, out_particles, cdf, u_buf):
    M = len(particles)
    s = 0.0
    for i in range(M):
        s += weights[i]
        cdf[i] = s
    cdf[M - 1] = 1.0

    for i in range(M):
        u_buf[i] = np.random.random()
    u_buf.sort()

    j = 0
    for i in range(M):
        u = u_buf[i]
        while j < M - 1 and cdf[j] < u:
            j += 1
        out_particles[i] = particles[j]


@njit(cache=True)
def _resample_systematic_nb(particles, weights, out_particles, cdf):
    M = len(particles)
    s = 0.0
    for i in range(M):
        s += weights[i]
        cdf[i] = s
    cdf[M - 1] = 1.0

    u0 = np.random.random()
    inv_M = 1.0 / M
    j = 0
    for i in range(M):
        u = (u0 + i) * inv_M
        while j < M - 1 and cdf[j] < u:
            j += 1
        out_particles[i] = particles[j]


@njit(cache=True)
def _bootstrap_filter_nb(
    y_centered,
    sigma,
    initial_mean,
    initial_std,
    M,
    is_linear,
    mu,
    phi,
    knots,
    a,
    b,
    c,
    d,
    left_val,
    left_slope,
    right_val,
    right_slope,
    is_student,
    nu,
    c_const,
    resampling_code,
    compute_pit,
    seed,
    residuals_out,
):
    np.random.seed(seed)

    T = len(y_centered)
    increments = np.zeros(T, dtype=np.float64)
    h = np.zeros(T, dtype=np.float64)
    pit = np.zeros(T, dtype=np.float64)

    particles = np.empty(M, dtype=np.float64)
    next_particles = np.empty(M, dtype=np.float64)
    weights = np.empty(M, dtype=np.float64)
    cdf = np.empty(M, dtype=np.float64)
    u_buf = np.empty(M, dtype=np.float64)

    for i in range(M):
        particles[i] = initial_mean + initial_std * np.random.normal()

    inv_sqrt_nu_ratio = 0.0
    half_nu_plus_1 = 0.0
    if is_student:
        inv_sqrt_nu_ratio = 1.0 / math.sqrt(nu / (nu - 2.0))
        half_nu_plus_1 = 0.5 * (nu + 1.0)

    log_M = math.log(float(M))
    inv_M = 1.0 / float(M)

    for t in range(T):
        y_t = y_centered[t]
        max_weight = -np.inf
        has_nan = False
        pit_sum = 0.0

        for i in range(M):
            if is_linear:
                p = mu + phi * (particles[i] - mu) + sigma * np.random.normal()
            else:
                p = (
                    eval_spline_scalar(
                        particles[i], knots, a, b, c, d, left_val, left_slope, right_val, right_slope
                    )
                    + sigma * np.random.normal()
                )
            particles[i] = p

            if is_student:
                s = math.exp(0.5 * p) * inv_sqrt_nu_ratio
                res = y_t / s
                w = c_const - math.log(s) - half_nu_plus_1 * math.log(1.0 + (res * res) / nu)
                if compute_pit:
                    residuals_out[t, i] = res
            else:
                ep = math.exp(p)
                w = -0.5 * _LOG_2PI - 0.5 * p - (y_t * y_t) / (2.0 * ep)
                if compute_pit:
                    z = y_t / math.exp(0.5 * p)
                    pit_sum += 0.5 * (1.0 + math.erf(z * _INV_SQRT2))

            weights[i] = w
            if math.isnan(w):
                has_nan = True
            elif w > max_weight:
                max_weight = w

        if has_nan or max_weight == -np.inf:
            return -np.inf, increments, h, pit, True

        if compute_pit and not is_student:
            pit[t] = pit_sum * inv_M

        sum_exp = 0.0
        for i in range(M):
            ew = math.exp(weights[i] - max_weight)
            weights[i] = ew
            sum_exp += ew

        increments[t] = math.log(sum_exp) + max_weight - log_M

        inv_sum_exp = 1.0 / sum_exp
        h_t = 0.0
        for i in range(M):
            wn = weights[i] * inv_sum_exp
            weights[i] = wn
            h_t += particles[i] * wn
        h[t] = h_t

        if resampling_code == 0:
            _resample_multinomial_nb(particles, weights, next_particles, cdf, u_buf)
        else:
            _resample_systematic_nb(particles, weights, next_particles, cdf)

        # Swap buffers without copying
        particles, next_particles = next_particles, particles

    log_likelihood = 0.0
    for t in range(T):
        log_likelihood += increments[t]
    return log_likelihood, increments, h, pit, False


def resample_particles_multinomial(particles, weights, rng):
    return rng.choice(particles, size=len(particles), p=weights)


def resample_particles_systematic(particles, weights, rng):
    N = len(particles)
    positions = (rng.random() + np.arange(N)) / N
    cumulative_sum = np.cumsum(weights)
    cumulative_sum[-1] = 1.0
    indexes = np.searchsorted(cumulative_sum, positions, side="right", sorter=None)
    return particles[indexes]


def bootstrap_filter_fast(
    y_centered,
    sigma,
    initial_mean,
    initial_std,
    M,
    *,
    is_linear=True,
    mu=0.0,
    phi=0.0,
    spline_params=None,
    nu=None,
    resampling="multinomial",
    rng=None,
    compute_pit=False,
):
    """Compiled bootstrap particle filter with optional PIT computation."""
    if rng is None:
        rng = np.random.default_rng()

    if resampling == "multinomial":
        resampling_code = 0
    elif resampling == "systematic":
        resampling_code = 1
    else:
        raise ValueError("Invalid resampling method. Choose 'multinomial' or 'systematic'.")

    y_arr = np.ascontiguousarray(y_centered, dtype=np.float64)
    seed = int(rng.integers(0, 2**31 - 1))

    if is_linear:
        knots = _DUMMY_KNOTS
        a = b = c = d = _DUMMY_COEFF
        left_val = left_slope = right_val = right_slope = 0.0
    else:
        knots, a, b, c, d, left_val, left_slope, right_val, right_slope = spline_params

    is_student = nu is not None
    if is_student:
        nu_f = float(nu)
        c_const = float(gammaln((nu_f + 1.0) / 2.0) - gammaln(nu_f / 2.0) - 0.5 * math.log(nu_f * math.pi))
        residuals_out = np.empty((len(y_arr), M), dtype=np.float64) if compute_pit else _DUMMY_RESIDUALS
    else:
        nu_f = 0.0
        c_const = 0.0
        residuals_out = _DUMMY_RESIDUALS

    log_likelihood, increments, h, pit, failed = _bootstrap_filter_nb(
        y_arr,
        float(sigma),
        float(initial_mean),
        float(initial_std),
        int(M),
        bool(is_linear),
        float(mu),
        float(phi),
        knots,
        a,
        b,
        c,
        d,
        float(left_val),
        float(left_slope),
        float(right_val),
        float(right_slope),
        bool(is_student),
        nu_f,
        c_const,
        resampling_code,
        bool(compute_pit),
        seed,
        residuals_out,
    )

    if failed:
        print("Warning: Max weight is -inf or NaN")
        return -np.inf, increments, h, pit

    if compute_pit and is_student:
        pit = np.mean(student_t.cdf(residuals_out, df=nu_f), axis=1)

    return float(log_likelihood), increments, h, pit


def bootstrap_filter(
    y_centered,
    sigma,
    initial_mean,
    initial_std,
    m_h,
    M,
    nu=None,
    resampling="multinomial",
    rng=None,
    compute_pit=True,
):
    """Drop-in compatible bootstrap filter supporting fast paths for SplineOptimized or callables."""
    from .spline_optimized import SplineOptimized

    if isinstance(m_h, SplineOptimized):
        return bootstrap_filter_fast(
            y_centered,
            sigma,
            initial_mean,
            initial_std,
            M,
            is_linear=False,
            spline_params=m_h.as_tuple(),
            nu=nu,
            resampling=resampling,
            rng=rng,
            compute_pit=compute_pit,
        )

    # Generic Python callable fallback (preserves drop-in compatibility)
    if rng is None:
        rng = np.random.default_rng()
    T = len(y_centered)
    increments = np.zeros(T)
    h = np.zeros(T)
    pit = np.zeros(T)
    particles = rng.normal(initial_mean, initial_std, size=M)
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) if nu is not None else 0
    for t in range(T):
        particles = m_h(particles) + rng.normal(0, sigma, size=M)
        if nu is not None:
            s = np.exp(particles / 2) / np.sqrt(nu / (nu - 2))
            residual = y_centered[t] / s
            if compute_pit:
                pit[t] = np.mean(student_t.cdf(residual, df=nu))
            weights = c - np.log(s) - (nu + 1) / 2 * np.log(1 + residual**2 / nu)
        else:
            if compute_pit:
                pit[t] = np.mean(
                    0.5 * (1.0 + np.vectorize(math.erf)((y_centered[t] / np.exp(particles / 2)) * _INV_SQRT2))
                )
            weights = -0.5 * _LOG_2PI - 0.5 * particles - (y_centered[t]) ** 2 / (2 * np.exp(particles))
        max_weight = np.max(weights)
        if max_weight == -np.inf or np.isnan(max_weight):
            print(f"Warning: Max weight is -inf or NaN at time {t}")
            return -np.inf, increments, h, pit
        exp_weights = np.exp(weights - max_weight)
        increments[t] = np.log(np.sum(exp_weights)) + max_weight - np.log(M)
        weights = exp_weights / np.sum(exp_weights)
        h[t] = np.sum(particles * weights)
        if resampling == "multinomial":
            particles = resample_particles_multinomial(particles, weights, rng=rng)
        elif resampling == "systematic":
            particles = resample_particles_systematic(particles, weights, rng=rng)
        else:
            raise ValueError("Invalid resampling method. Choose 'multinomial' or 'systematic'.")
    log_likelihood = np.sum(increments)
    return log_likelihood, increments, h, pit
