import math
import numpy as np
from abc import ABC, abstractmethod

from .filter import bootstrap_filter
from .transitions import mh_sv_basic
from .spline import Spline, K_gen, build_spline_solver

_TWO_LOG_10 = 2.0 * math.log(10.0)


class SVModel(ABC):
    def __init__(self, y, x=None, obs="gaussian"):
        self.y = np.ascontiguousarray(y, dtype=np.float64)
        self.x = None if x is None else np.ascontiguousarray(x, dtype=np.float64)
        self.obs = obs

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "obs" not in self.__dict__:
            self.obs = "gaussian"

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
        return math.sqrt(math.exp(params["log_sigma2"]))

    def compute_y_centered(self, params, y=None, x=None):
        if y is None:
            y = self.y
        if x is None:
            x = self.x
        if x is not None:
            y_centered = y - (params["alpha"] + params["beta"] * x)
        else:
            y_centered = y - params["alpha"]
        return y_centered

    def nu(self, params):
        if self.obs == "gaussian":
            return None
        return 2.0 + math.exp(params["log_nu"])

    def obs_log_prior(self, params):
        """
        Log-prior for heavy-tailed parameter nu = 2 + exp(log_nu):
        log(nu - 2) + gamma.logpdf(nu, a=2, scale=10) (Juarez & Steel, 2010).
        """
        if self.obs == "gaussian":
            return 0.0
        log_nu = float(params["log_nu"])
        nu = 2.0 + math.exp(log_nu)
        return log_nu + math.log(nu) - 0.1 * nu - _TWO_LOG_10

    def log_likelihood(self, params, M, rng, resampling="multinomial", y_centered=None, noise=None):
        if not self.is_valid(params):
            return -np.inf
        if y_centered is None:
            y_centered = self.compute_y_centered(params)
        sigma = self.sigma(params)
        nu = self.nu(params)
        m_h = self.transition(params)
        initial_mean, initial_std = self.initial_distribution(params)
        log_likelihood, _, _, _ = bootstrap_filter(
            y_centered, sigma, initial_mean, initial_std, m_h, M, nu=nu, resampling=resampling, rng=rng, compute_pit=False, noise=noise
        )
        return log_likelihood

    def run_filter(self, params, M, rng, resampling="multinomial", y=None, x=None, compute_pit=True, noise=None):
        y_centered = self.compute_y_centered(params, y=y, x=x)
        sigma = self.sigma(params)
        nu = self.nu(params)
        m_h = self.transition(params)
        initial_mean, initial_std = self.initial_distribution(params)
        log_likelihood, increments, h, pit = bootstrap_filter(
            y_centered,
            sigma,
            initial_mean,
            initial_std,
            m_h,
            M,
            nu=nu,
            resampling=resampling,
            rng=rng,
            compute_pit=compute_pit,
            noise=noise,
        )
        return log_likelihood, increments, h, pit


class BasicSV(SVModel):
    def is_valid(self, params):
        return abs(params["phi"]) < 1

    def log_prior(self, params):
        if not self.is_valid(params):
            return -np.inf
        log_prior = 0.0
        for param in params:
            if param == "log_nu":
                log_prior += self.obs_log_prior(params)
            else:
                log_prior += -(params[param] ** 2) / 200.0
        return log_prior

    def transition(self, params):
        fn = mh_sv_basic(params["mu"], params["phi"])
        fn.mu = params["mu"]
        fn.phi = params["phi"]
        return fn

    def initial_distribution(self, params):
        mean = params["mu"]
        std = self.sigma(params) / math.sqrt(1.0 - params["phi"] ** 2)
        return mean, std


class SemiparametricSV(SVModel):
    def __init__(self, y, knots, lam, initial_mean, initial_std, x=None, obs="gaussian"):
        super().__init__(y, x, obs)
        self.knots = np.ascontiguousarray(knots, dtype=np.float64)
        self._solver_cache = build_spline_solver(self.knots)
        self.K = K_gen(self.knots)
        self.lam = lam
        self.initial_mean = initial_mean
        self.initial_std = initial_std
        self._cached_spline = None

    def __setstate__(self, state):
        super().__setstate__(state)
        if "_solver_cache" not in self.__dict__:
            self._solver_cache = build_spline_solver(self.knots)
        if "_cached_spline" not in self.__dict__:
            self._cached_spline = None

    def _get_spline(self, g):
        g_arr = np.asarray(g, dtype=np.float64)
        if self._cached_spline is not None and np.array_equal(g_arr, self._cached_spline.g):
            return self._cached_spline
        spline = Spline(g_arr, self.knots, solver_cache=self._solver_cache)
        self._cached_spline = spline
        return spline

    def is_valid(self, params):
        spline = self._get_spline(params["g"])
        left_slope, right_slope = spline.get_slopes_ext()
        return abs(left_slope) <= 1 and abs(right_slope) <= 1

    def log_prior(self, params):
        if not self.is_valid(params):
            return -np.inf
        log_prior = 0.0
        for param in params:
            if param == "g":
                log_prior += -0.5 * self.lam * float(params["g"].T @ self.K @ params["g"])
            elif param == "log_nu":
                log_prior += self.obs_log_prior(params)
            else:
                log_prior += -(params[param] ** 2) / 200.0
        return log_prior

    def transition(self, params):
        return self._get_spline(params["g"])

    def initial_distribution(self, params):
        return self.initial_mean, self.initial_std
