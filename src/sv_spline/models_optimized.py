from abc import ABC, abstractmethod
import math
import numpy as np

from .filter_optimized import bootstrap_filter_fast
from .spline_optimized import SplineOptimized, K_gen, build_spline_solver
from .transitions import mh_sv_basic

_TWO_LOG_10 = 2.0 * math.log(10.0)


class SVModel(ABC):
    def __init__(self, y, x=None, obs="gaussian"):
        self.y = np.ascontiguousarray(y, dtype=np.float64)
        self.x = None if x is None else np.ascontiguousarray(x, dtype=np.float64)
        self.obs = obs

    @abstractmethod
    def is_valid(self, params):
        pass

    @abstractmethod
    def log_prior(self, params):
        pass

    @abstractmethod
    def transition(self, params):
        pass

    @abstractmethod
    def initial_distribution(self, params):
        pass

    def sigma(self, params):
        return math.sqrt(math.exp(float(params["log_sigma2"])))

    def compute_y_centered(self, params, y=None, x=None):
        if y is None:
            y = self.y
        if x is None:
            x = self.x
        if x is not None:
            return np.ascontiguousarray(y - (params["alpha"] + params["beta"] * x), dtype=np.float64)
        return np.ascontiguousarray(y - params["alpha"], dtype=np.float64)

    def nu(self, params):
        if self.obs == "gaussian":
            return None
        return 2.0 + math.exp(float(params["log_nu"]))

    def obs_log_prior(self, params):
        """
        Compute log-prior for heavy-tailed parameter nu = 2 + exp(log_nu):
        log(nu - 2) + gamma.logpdf(nu, a=2, scale=10) (Juarez and Steel, 2010).
        """
        if self.obs == "gaussian":
            return 0.0
        log_nu = float(params["log_nu"])
        nu = 2.0 + math.exp(log_nu)
        return log_nu + math.log(nu) - 0.1 * nu - _TWO_LOG_10

    @abstractmethod
    def log_likelihood(self, params, M, rng, resampling="multinomial", y_centered=None):
        pass

    @abstractmethod
    def run_filter(self, params, M, rng, resampling="multinomial", y=None, x=None, compute_pit=True):
        pass


class BasicSV(SVModel):
    def is_valid(self, params):
        return abs(params["phi"]) < 1.0

    def log_prior(self, params):
        if not self.is_valid(params):
            return -np.inf
        log_prior = 0.0
        for param, val in params.items():
            if param == "log_nu":
                log_prior += self.obs_log_prior(params)
            else:
                log_prior += -(float(val) ** 2) / 200.0
        return log_prior

    def transition(self, params):
        return mh_sv_basic(params["mu"], params["phi"])

    def initial_distribution(self, params):
        mean = float(params["mu"])
        std = self.sigma(params) / math.sqrt(1.0 - float(params["phi"]) ** 2)
        return mean, std

    def log_likelihood(self, params, M, rng, resampling="multinomial", y_centered=None):
        if not self.is_valid(params):
            return -np.inf
        if y_centered is None:
            y_centered = self.compute_y_centered(params)
        sigma = self.sigma(params)
        nu = self.nu(params)
        initial_mean, initial_std = self.initial_distribution(params)
        log_likelihood, _, _, _ = bootstrap_filter_fast(
            y_centered,
            sigma,
            initial_mean,
            initial_std,
            M,
            is_linear=True,
            mu=float(params["mu"]),
            phi=float(params["phi"]),
            nu=nu,
            resampling=resampling,
            rng=rng,
            compute_pit=False,
        )
        return log_likelihood

    def run_filter(self, params, M, rng, resampling="multinomial", y=None, x=None, compute_pit=True):
        y_centered = self.compute_y_centered(params, y=y, x=x)
        sigma = self.sigma(params)
        nu = self.nu(params)
        initial_mean, initial_std = self.initial_distribution(params)
        return bootstrap_filter_fast(
            y_centered,
            sigma,
            initial_mean,
            initial_std,
            M,
            is_linear=True,
            mu=float(params["mu"]),
            phi=float(params["phi"]),
            nu=nu,
            resampling=resampling,
            rng=rng,
            compute_pit=compute_pit,
        )


class SemiparametricSV(SVModel):
    def __init__(self, y, knots, lam, initial_mean, initial_std, x=None, obs="gaussian"):
        super().__init__(y, x, obs)
        self.knots = np.ascontiguousarray(knots, dtype=np.float64)
        self._solver_cache = build_spline_solver(self.knots)
        self.K = np.ascontiguousarray(K_gen(self.knots), dtype=np.float64)
        self.lam = float(lam)
        self.initial_mean = float(initial_mean)
        self.initial_std = float(initial_std)
        self._cached_spline = None

    def _get_spline(self, g):
        g_arr = np.asarray(g, dtype=np.float64)
        if self._cached_spline is not None and np.array_equal(g_arr, self._cached_spline.g):
            return self._cached_spline
        spline = SplineOptimized(g_arr, self.knots, solver_cache=self._solver_cache)
        self._cached_spline = spline
        return spline

    def is_valid(self, params):
        spline = self._get_spline(params["g"])
        left_slope, right_slope = spline.get_slopes_ext()
        return abs(left_slope) <= 1.0 and abs(right_slope) <= 1.0

    def log_prior(self, params):
        if not self.is_valid(params):
            return -np.inf
        log_prior = 0.0
        for param, val in params.items():
            if param == "g":
                g = np.asarray(val, dtype=np.float64)
                log_prior += -0.5 * self.lam * float(g.T @ self.K @ g)
            elif param == "log_nu":
                log_prior += self.obs_log_prior(params)
            else:
                log_prior += -(float(val) ** 2) / 200.0
        return log_prior

    def transition(self, params):
        return self._get_spline(params["g"])

    def initial_distribution(self, params):
        return self.initial_mean, self.initial_std

    def log_likelihood(self, params, M, rng, resampling="multinomial", y_centered=None):
        spline = self._get_spline(params["g"])
        left_slope, right_slope = spline.get_slopes_ext()
        if not (abs(left_slope) <= 1.0 and abs(right_slope) <= 1.0):
            return -np.inf
        if y_centered is None:
            y_centered = self.compute_y_centered(params)
        sigma = self.sigma(params)
        nu = self.nu(params)
        log_likelihood, _, _, _ = bootstrap_filter_fast(
            y_centered,
            sigma,
            self.initial_mean,
            self.initial_std,
            M,
            is_linear=False,
            spline_params=spline.as_tuple(),
            nu=nu,
            resampling=resampling,
            rng=rng,
            compute_pit=False,
        )
        return log_likelihood

    def run_filter(self, params, M, rng, resampling="multinomial", y=None, x=None, compute_pit=True):
        y_centered = self.compute_y_centered(params, y=y, x=x)
        sigma = self.sigma(params)
        nu = self.nu(params)
        spline = self._get_spline(params["g"])
        return bootstrap_filter_fast(
            y_centered,
            sigma,
            self.initial_mean,
            self.initial_std,
            M,
            is_linear=False,
            spline_params=spline.as_tuple(),
            nu=nu,
            resampling=resampling,
            rng=rng,
            compute_pit=compute_pit,
        )
