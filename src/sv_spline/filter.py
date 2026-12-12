import math
import numpy as np
from numba import njit
from scipy.special import gammaln, ndtr
from scipy.stats import t as student_t

from .spline import Spline, eval_spline_scalar

# Precomputed constants reused across all time steps and filter calls
_LOG_2PI = math.log(2.0 * math.pi)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)

# Placeholder arrays passed to the Numba kernel when spline or Student-t PIT buffers are unused
_DUMMY_KNOTS = np.array([0.0, 1.0], dtype=np.float64)
_DUMMY_COEFF = np.array([0.0], dtype=np.float64)
_DUMMY_RESID = np.empty((1, 1), dtype=np.float64)


def resample_particles_multinomial(particles, weights, rng):
    """Inverse-CDF multinomial resampling (faster than rng.choice(..., p=weights))."""
    cumulative_sum = np.cumsum(weights)
    cumulative_sum[-1] = 1.0  # avoid round-off errors
    indexes = np.searchsorted(cumulative_sum, rng.random(len(particles)), side="right")
    return particles[indexes]


def resample_particles_systematic(particles, weights, rng):
    """Systematic resampling with a single uniform draw and O(N log N) searchsorted."""
    N = len(particles)
    positions = (rng.random() + np.arange(N)) / N
    cumulative_sum = np.cumsum(weights)
    cumulative_sum[-1] = 1.0  # avoid round-off errors
    indexes = np.searchsorted(cumulative_sum, positions, side="right", sorter=None)
    return particles[indexes]


@njit(cache=True)
def _resample_nb(particles, weights, out_particles, cdf, u_buf, systematic):
    """
    Compiled in-place resampling writing into `out_particles`.
    Uses sorted uniform draws + an O(M) two-pointer scan over the CDF.
    """
    M = len(particles)
    s = 0.0
    for i in range(M):
        s += weights[i]
        cdf[i] = s
    cdf[M - 1] = 1.0

    if systematic:
        # Evenly spaced stratified points with a single random offset
        u0 = np.random.random()
        inv_M = 1.0 / M
        for i in range(M):
            u_buf[i] = (u0 + i) * inv_M
    else:
        # Multinomial: M i.i.d. uniforms sorted ascending for linear-time CDF lookup
        for i in range(M):
            u_buf[i] = np.random.random()
        u_buf.sort()

    # Two-pointer merge: both u_buf and cdf are non-decreasing
    j = 0
    for i in range(M):
        u = u_buf[i]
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
    systematic,
    compute_pit,
    seed,
    residuals_out,
):
    """
    Numba-compiled bootstrap particle filter.
    Reuses pre-allocated work buffers across all T steps and fuses particle propagation,
    log-weight computation, and max-weight tracking into a single pass over M.
    """
    # Numba cannot call NumPy Generator methods, so we seed Numba's PRNG per call
    np.random.seed(seed)
    T = len(y_centered)
    increments = np.zeros(T, dtype=np.float64)
    h = np.zeros(T, dtype=np.float64)
    pit = np.zeros(T, dtype=np.float64)

    # Pre-allocate all working arrays once outside the time loop
    particles = np.empty(M, dtype=np.float64)
    next_particles = np.empty(M, dtype=np.float64)
    weights = np.empty(M, dtype=np.float64)
    cdf = np.empty(M, dtype=np.float64)
    u_buf = np.empty(M, dtype=np.float64)

    for i in range(M):
        particles[i] = initial_mean + initial_std * np.random.normal()

    # Precompute loop-invariant constants
    inv_sqrt_nu_ratio = 1.0 / math.sqrt(nu / (nu - 2.0)) if is_student else 0.0
    half_nu_plus_1 = 0.5 * (nu + 1.0) if is_student else 0.0
    log_M = math.log(float(M))
    inv_M = 1.0 / float(M)

    for t in range(T):
        y_t = y_centered[t]
        max_weight = -np.inf
        has_nan = False
        pit_sum = 0.0

        # Pass 1: propagate each particle, compute its log-weight, and track max_weight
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
                # Variance-standardized Student-t scale: exp(h/2) / sqrt(nu / (nu - 2))
                s = math.exp(0.5 * p) * inv_sqrt_nu_ratio
                res = y_t / s
                w = c_const - math.log(s) - half_nu_plus_1 * math.log(1.0 + (res * res) / nu)
                if compute_pit:
                    # Student-t CDF is evaluated vectorized in Python after the loop
                    residuals_out[t, i] = res
            else:
                w = -0.5 * _LOG_2PI - 0.5 * p - (y_t * y_t) / (2.0 * math.exp(p))
                if compute_pit:
                    # Inline Gaussian CDF via math.erf (avoids scipy.stats.norm.cdf overhead)
                    pit_sum += 0.5 * (1.0 + math.erf((y_t / math.exp(0.5 * p)) * _INV_SQRT2))

            weights[i] = w
            if math.isnan(w):
                has_nan = True
            elif w > max_weight:
                max_weight = w

        # Match np.max(weights) failure behavior if all weights underflow or any is NaN
        if has_nan or max_weight == -np.inf:
            return -np.inf, increments, h, pit, True

        if compute_pit and not is_student:
            pit[t] = pit_sum * inv_M

        # Pass 2: log-sum-exp stabilization for marginal likelihood increment
        sum_exp = 0.0
        for i in range(M):
            ew = math.exp(weights[i] - max_weight)
            weights[i] = ew
            sum_exp += ew

        increments[t] = math.log(sum_exp) + max_weight - log_M

        # Pass 3: normalize weights and compute filtered log-volatility estimate h[t]
        inv_sum_exp = 1.0 / sum_exp
        h_t = 0.0
        for i in range(M):
            wn = weights[i] * inv_sum_exp
            weights[i] = wn
            h_t += particles[i] * wn
        h[t] = h_t

        # Resample into next_particles and swap buffer references (zero copy)
        _resample_nb(particles, weights, next_particles, cdf, u_buf, systematic)
        particles, next_particles = next_particles, particles

    return np.sum(increments), increments, h, pit, False


@njit(cache=True)
def _init_noise_nb(T, M, seed):
    np.random.seed(seed)
    u_init = np.empty(M, dtype=np.float64)
    for i in range(M):
        u_init[i] = np.random.normal()
    u_trans = np.empty((T, M), dtype=np.float64)
    for t in range(T):
        for i in range(M):
            u_trans[t, i] = np.random.normal()
    u_res = np.empty(T, dtype=np.float64)
    for t in range(T):
        u_res[t] = np.random.normal()
    return u_init, u_trans, u_res


@njit(cache=True, error_model="numpy")
def _propose_noise_nb(u_init, u_trans, u_res, out_init, out_trans, out_res, rho, seed):
    np.random.seed(seed)
    s = math.sqrt(1.0 - rho * rho)
    M = len(u_init)
    T = len(u_res)
    for i in range(M):
        out_init[i] = rho * u_init[i] + s * np.random.normal()
    for t in range(T):
        out_res[t] = rho * u_res[t] + s * np.random.normal()
        for i in range(M):
            out_trans[t, i] = rho * u_trans[t, i] + s * np.random.normal()


@njit(cache=True, error_model="numpy")
def _bootstrap_filter_correlated_nb(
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
    u_init,
    u_trans,
    u_res,
):
    """
    Correlated bootstrap filter (systematic resampling on sorted particles).
    """
    T = len(y_centered)
    increments = np.zeros(T, dtype=np.float64)
    h = np.zeros(T, dtype=np.float64)
    pit = np.zeros(T, dtype=np.float64)

    particles = np.empty(M, dtype=np.float64)
    next_particles = np.empty(M, dtype=np.float64)
    sorted_particles = np.empty(M, dtype=np.float64)
    sorted_weights = np.empty(M, dtype=np.float64)
    weights = np.empty(M, dtype=np.float64)
    cdf = np.empty(M, dtype=np.float64)

    for i in range(M):
        particles[i] = initial_mean + initial_std * u_init[i]

    inv_sqrt_nu_ratio = 1.0 / math.sqrt(nu / (nu - 2.0)) if is_student else 0.0
    half_nu_plus_1 = 0.5 * (nu + 1.0) if is_student else 0.0
    log_M = math.log(float(M))
    inv_M = 1.0 / float(M)

    for t in range(T):
        y_t = y_centered[t]
        max_weight = -np.inf
        has_nan = False

        for i in range(M):
            eps_t = u_trans[t, i]
            if is_linear:
                p = mu + phi * (particles[i] - mu) + sigma * eps_t
            else:
                p = (
                    eval_spline_scalar(
                        particles[i], knots, a, b, c, d, left_val, left_slope, right_val, right_slope
                    )
                    + sigma * eps_t
                )
            particles[i] = p

            if is_student:
                s = math.exp(0.5 * p) * inv_sqrt_nu_ratio
                res = y_t / s
                w = c_const - math.log(s) - half_nu_plus_1 * math.log(1.0 + (res * res) / nu)
            else:
                w = -0.5 * _LOG_2PI - 0.5 * p - (y_t * y_t) / (2.0 * math.exp(p))

            weights[i] = w
            if math.isnan(w):
                has_nan = True
            elif w > max_weight:
                max_weight = w

        if has_nan or max_weight == -np.inf:
            return -np.inf, increments, h, pit, True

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

        # Tri des particules avant resampling systématique (clé du Correlated PMMH 1D)
        idx = np.argsort(particles)
        s_w = 0.0
        for i in range(M):
            k = idx[i]
            sorted_particles[i] = particles[k]
            sw = weights[k]
            sorted_weights[i] = sw
            s_w += sw
            cdf[i] = s_w
        cdf[M - 1] = 1.0

        u0 = 0.5 * (1.0 + math.erf(u_res[t] * _INV_SQRT2))
        if u0 >= 1.0:
            u0 = 1.0 - 1e-12
        elif u0 < 0.0:
            u0 = 0.0

        j = 0
        for i in range(M):
            u = (u0 + i) * inv_M
            while j < M - 1 and cdf[j] < u:
                j += 1
            next_particles[i] = sorted_particles[j]

        particles, next_particles = next_particles, particles

    return np.sum(increments), increments, h, pit, False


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
    noise=None,
):
    """
    Bootstrap particle filter.
    Dispatches Spline and linear (mu, phi) transitions to the Numba-compiled kernel;
    falls back to a pure-NumPy loop for arbitrary Python callables.
    Set compute_pit=False during PMMH to skip unnecessary CDF evaluations.
    """
    if rng is None:
        rng = np.random.default_rng()
    if resampling not in ("multinomial", "systematic"):
        raise ValueError("Invalid resampling method. Choose 'multinomial' or 'systematic'.")

    is_spline = isinstance(m_h, Spline)
    is_linear = hasattr(m_h, "mu") and hasattr(m_h, "phi")

    # Fast compiled path for BasicSV (linear) and SemiparametricSV (Spline)
    if is_spline or is_linear:
        y_arr = np.ascontiguousarray(y_centered, dtype=np.float64)
        is_student = nu is not None
        nu_f = float(nu) if is_student else 0.0
        c_const = (
            float(gammaln((nu_f + 1.0) / 2.0) - gammaln(nu_f / 2.0) - 0.5 * math.log(nu_f * math.pi))
            if is_student
            else 0.0
        )
        # Only allocate (T, M) residual storage when Student-t PITs are actually requested
        residuals_out = np.empty((len(y_arr), M), dtype=np.float64) if (compute_pit and is_student) else _DUMMY_RESID

        if is_linear:
            mu, phi = float(m_h.mu), float(m_h.phi)
            knots = _DUMMY_KNOTS
            a = b = c = d = _DUMMY_COEFF
            lv = ls = rv = rs = 0.0
        else:
            mu = phi = 0.0
            knots, a, b, c, d = m_h.knots, m_h.a, m_h.b, m_h.c, m_h.d
            lv, ls, rv, rs = float(m_h.left_value), float(m_h.left_slope), float(m_h.right_value), float(m_h.right_slope)


        if noise is not None:
            u_init, u_trans, u_res = noise
            ll, increments, h, pit, failed = _bootstrap_filter_correlated_nb(
                y_arr, float(sigma), float(initial_mean), float(initial_std), int(M),
                is_linear, mu, phi, knots, a, b, c, d, lv, ls, rv, rs,
                is_student, nu_f, c_const, u_init, u_trans, u_res,
            )
            if failed:
                return -np.inf, increments, h, pit
            return float(ll), increments, h, pit

        ll, increments, h, pit, failed = _bootstrap_filter_nb(
            y_arr,
            float(sigma),
            float(initial_mean),
            float(initial_std),
            int(M),
            is_linear,
            mu,
            phi,
            knots,
            a,
            b,
            c,
            d,
            lv,
            ls,
            rv,
            rs,
            is_student,
            nu_f,
            c_const,
            resampling == "systematic",
            bool(compute_pit),
            int(rng.integers(0, 2**31 - 1)),
            residuals_out,
        )
        if failed:
            print("Warning: Max weight is -inf or NaN")
            return -np.inf, increments, h, pit
        if compute_pit and is_student:
            pit = np.mean(student_t.cdf(residuals_out, df=nu_f), axis=1)
        return float(ll), increments, h, pit

    # Generic Python callable fallback (mirrors original filter.py)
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
            weights = c - np.log(s) - (nu + 1) / 2 * np.log1p(residual**2 / nu)
        else:
            exp_p = np.exp(particles)
            if compute_pit:
                pit[t] = np.mean(ndtr(y_centered[t] / np.sqrt(exp_p)))
            weights = -0.5 * _LOG_2PI - 0.5 * particles - (y_centered[t]) ** 2 / (2 * exp_p)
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
        else:
            particles = resample_particles_systematic(particles, weights, rng=rng)
    return np.sum(increments), increments, h, pit
