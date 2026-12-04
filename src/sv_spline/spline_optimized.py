import numpy as np
from numba import njit


def knots_gen(a, b, n):
    assert n > 0, "n must be positive"
    assert b > a, "b must be greater than a"
    return np.linspace(a, b, n + 1, dtype=np.float64)


def Q_R_gen(knots):
    K = len(knots) - 1
    Q = np.zeros((K + 1, K - 1), dtype=np.float64)
    R = np.zeros((K - 1, K - 1), dtype=np.float64)
    for k in range(K - 1):
        h0 = knots[k + 1] - knots[k]
        h1 = knots[k + 2] - knots[k + 1]
        Q[k, k] = 1.0 / h0
        Q[k + 1, k] = -1.0 / h0 - 1.0 / h1
        Q[k + 2, k] = 1.0 / h1
        R[k, k] = (h0 + h1) / 3.0
        if k < K - 2:
            R[k + 1, k] = h1 / 6.0
        if k > 0:
            R[k - 1, k] = h0 / 6.0
    return Q, R


def K_gen(knots):
    Q, R = Q_R_gen(knots)
    return Q @ np.linalg.solve(R, Q.T)


def K_decomp(K):
    eigenvalues, eigenvectors = np.linalg.eigh(K)
    return eigenvalues, eigenvectors


def build_spline_solver(knots):
    """Precompute knot spacings and R^{-1} Q^T for natural cubic splines on fixed knots."""
    knots = np.ascontiguousarray(knots, dtype=np.float64)
    h = np.ascontiguousarray(np.diff(knots), dtype=np.float64)
    K = len(knots) - 1
    if K > 1:
        Q, R = Q_R_gen(knots)
        solve_mat = np.ascontiguousarray(np.linalg.solve(R, Q.T), dtype=np.float64)
    else:
        solve_mat = np.zeros((0, K + 1), dtype=np.float64)
    return knots, h, solve_mat


@njit(cache=True)
def compute_spline_coeffs(g, knots, h, solve_mat):
    """Compute natural cubic spline piecewise coefficients and boundary slopes."""
    K = len(knots) - 1
    gamma = np.zeros(K + 1, dtype=np.float64)
    if K > 1:
        # solve_mat is (K-1, K+1), g is (K+1,)
        for r in range(K - 1):
            acc = 0.0
            for c_idx in range(K + 1):
                acc += solve_mat[r, c_idx] * g[c_idx]
            gamma[r + 1] = acc

    a = np.empty(K, dtype=np.float64)
    b = np.empty(K, dtype=np.float64)
    c = np.empty(K, dtype=np.float64)
    d = np.empty(K, dtype=np.float64)

    for k in range(K):
        hk = h[k]
        gk = g[k]
        gk1 = g[k + 1]
        gamk = gamma[k]
        gamk1 = gamma[k + 1]
        a[k] = gk
        c[k] = 0.5 * gamk
        d[k] = (gamk1 - gamk) / (6.0 * hk)
        b[k] = (gk1 - gk) / hk - (hk / 6.0) * (2.0 * gamk + gamk1)

    left_val = g[0]
    right_val = g[K]
    left_slope = b[0]
    h_last = h[K - 1]
    right_slope = b[K - 1] + 2.0 * c[K - 1] * h_last + 3.0 * d[K - 1] * h_last * h_last
    return a, b, c, d, left_val, left_slope, right_val, right_slope


@njit(cache=True)
def eval_spline_scalar(x, knots, a, b, c, d, left_val, left_slope, right_val, right_slope):
    """Evaluate natural cubic spline with linear boundary extrapolation at a scalar."""
    K = len(knots) - 1
    t0 = knots[0]
    tK = knots[K]
    if x < t0:
        return left_val + left_slope * (x - t0)
    if x > tK:
        return right_val + right_slope * (x - tK)

    lo = 0
    hi = K - 1
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if knots[mid] <= x:
            lo = mid
        else:
            hi = mid - 1
    delta = x - knots[lo]
    return a[lo] + delta * (b[lo] + delta * (c[lo] + delta * d[lo]))


@njit(cache=True)
def eval_spline_array(x_arr, knots, a, b, c, d, left_val, left_slope, right_val, right_slope):
    """Evaluate natural cubic spline with linear boundary extrapolation on a 1D array."""
    n = len(x_arr)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = eval_spline_scalar(
            x_arr[i], knots, a, b, c, d, left_val, left_slope, right_val, right_slope
        )
    return out


@njit(cache=True)
def eval_spline_deriv_array(x_arr, knots, b, c, d, left_slope, right_slope):
    """Evaluate first derivative of the extended natural cubic spline on a 1D array."""
    n = len(x_arr)
    K = len(knots) - 1
    t0 = knots[0]
    tK = knots[K]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        x = x_arr[i]
        if x < t0:
            out[i] = left_slope
        elif x > tK:
            out[i] = right_slope
        else:
            lo = 0
            hi = K - 1
            while lo < hi:
                mid = (lo + hi + 1) >> 1
                if knots[mid] <= x:
                    lo = mid
                else:
                    hi = mid - 1
            delta = x - knots[lo]
            out[i] = b[lo] + delta * (2.0 * c[lo] + 3.0 * d[lo] * delta)
    return out


class SplineOptimized:
    def __init__(self, g, knots, solver_cache=None):
        self.g = np.ascontiguousarray(g, dtype=np.float64)
        if solver_cache is not None:
            self.knots, self.h, self.solve_mat = solver_cache
        else:
            self.knots, self.h, self.solve_mat = build_spline_solver(knots)

        (
            self.a,
            self.b,
            self.c,
            self.d,
            self.left_value,
            self.left_slope,
            self.right_value,
            self.right_slope,
        ) = compute_spline_coeffs(self.g, self.knots, self.h, self.solve_mat)

    def get_slopes_ext(self):
        return float(self.left_slope), float(self.right_slope)

    def spline_derivative(self):
        grid = np.linspace(self.knots[0], self.knots[-1], 100)
        derivative_values = eval_spline_deriv_array(
            grid, self.knots, self.b, self.c, self.d, self.left_slope, self.right_slope
        )
        return grid, derivative_values

    def as_tuple(self):
        return (
            self.knots,
            self.a,
            self.b,
            self.c,
            self.d,
            float(self.left_value),
            float(self.left_slope),
            float(self.right_value),
            float(self.right_slope),
        )

    def __call__(self, h):
        h_array = np.asarray(h, dtype=np.float64)
        if h_array.ndim == 0:
            return float(
                eval_spline_scalar(
                    float(h_array),
                    self.knots,
                    self.a,
                    self.b,
                    self.c,
                    self.d,
                    self.left_value,
                    self.left_slope,
                    self.right_value,
                    self.right_slope,
                )
            )
        flat = np.ascontiguousarray(h_array.ravel(), dtype=np.float64)
        res = eval_spline_array(
            flat,
            self.knots,
            self.a,
            self.b,
            self.c,
            self.d,
            self.left_value,
            self.left_slope,
            self.right_value,
            self.right_slope,
        )
        return res.reshape(h_array.shape)
