import numpy as np
from numba import njit


def knots_gen(a, b, n):
    assert n > 0, "n must be positive"
    assert b > a, "b must be greater than a"
    return np.linspace(a, b, n + 1)


def Q_R_gen(knots):
    K = len(knots) - 1
    Q = np.zeros((K + 1, K - 1))
    R = np.zeros((K - 1, K - 1))
    for k in range(K - 1):
        h0 = knots[k + 1] - knots[k]
        h1 = knots[k + 2] - knots[k + 1]
        Q[k, k] = 1 / h0
        Q[k + 1, k] = -1 / h0 - 1 / h1
        Q[k + 2, k] = 1 / h1
        R[k, k] = (h0 + h1) / 3
        if k < K - 2:
            R[k + 1, k] = h1 / 6
        if k > 0:
            R[k - 1, k] = h0 / 6
    return Q, R


def K_gen(knots):
    Q, R = Q_R_gen(knots)
    return Q @ np.linalg.solve(R, Q.T)


def K_decomp(K):
    eigenvalues, eigenvectors = np.linalg.eigh(K)
    return eigenvalues, eigenvectors


def build_spline_solver(knots):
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
def _compute_spline_coeffs(g, knots, h, solve_mat):
    K = len(knots) - 1
    gamma = np.zeros(K + 1, dtype=np.float64)
    if K > 1:
        gamma[1:K] = solve_mat @ g

    a = np.empty(K, dtype=np.float64)
    b = np.empty(K, dtype=np.float64)
    c = np.empty(K, dtype=np.float64)
    d = np.empty(K, dtype=np.float64)
    for k in range(K):
        hk = h[k]
        a[k] = g[k]
        c[k] = 0.5 * gamma[k]
        d[k] = (gamma[k + 1] - gamma[k]) / (6.0 * hk)
        b[k] = (g[k + 1] - g[k]) / hk - (hk / 6.0) * (2.0 * gamma[k] + gamma[k + 1])

    left_slope = b[0]
    h_last = h[K - 1]
    right_slope = b[K - 1] + 2.0 * c[K - 1] * h_last + 3.0 * d[K - 1] * h_last * h_last
    return a, b, c, d, g[0], left_slope, g[K], right_slope


@njit(cache=True)
def eval_spline_scalar(x, knots, a, b, c, d, left_val, left_slope, right_val, right_slope):
    K = len(knots) - 1
    if x < knots[0]:
        return left_val + left_slope * (x - knots[0])
    if x > knots[K]:
        return right_val + right_slope * (x - knots[K])
    lo, hi = 0, K - 1
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if knots[mid] <= x:
            lo = mid
        else:
            hi = mid - 1
    delta = x - knots[lo]
    return a[lo] + delta * (b[lo] + delta * (c[lo] + delta * d[lo]))


@njit(cache=True)
def _eval_spline_array(x_arr, knots, a, b, c, d, left_val, left_slope, right_val, right_slope):
    out = np.empty(len(x_arr), dtype=np.float64)
    for i in range(len(x_arr)):
        out[i] = eval_spline_scalar(
            x_arr[i], knots, a, b, c, d, left_val, left_slope, right_val, right_slope
        )
    return out


class Spline:
    def __init__(self, g, knots, solver_cache=None):
        self.g = np.ascontiguousarray(g, dtype=np.float64)
        if solver_cache is not None:
            self.knots, self.h, self._solve_mat = solver_cache
        else:
            self.knots, self.h, self._solve_mat = build_spline_solver(knots)
        (
            self.a,
            self.b,
            self.c,
            self.d,
            self.left_value,
            self.left_slope,
            self.right_value,
            self.right_slope,
        ) = _compute_spline_coeffs(self.g, self.knots, self.h, self._solve_mat)

    def get_slopes_ext(self):
        return float(self.left_slope), float(self.right_slope)

    def spline_derivative(self):
        grid = np.linspace(self.knots[0], self.knots[-1], 100)
        idx = np.clip(np.searchsorted(self.knots, grid, side="right") - 1, 0, len(self.knots) - 2)
        delta = grid - self.knots[idx]
        derivative_values = self.b[idx] + delta * (2.0 * self.c[idx] + 3.0 * self.d[idx] * delta)
        return grid, derivative_values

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
        res = _eval_spline_array(
            np.ascontiguousarray(h_array.ravel(), dtype=np.float64),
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
