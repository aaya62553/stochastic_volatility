import numpy as np
from abc import ABC, abstractmethod
from .filter import bootstrap_filter
from .transitions import mh_sv_basic
from .spline import Spline, K_gen
from scipy.stats import gamma


class SVModel(ABC):
    def __init__(self, y, x=None, obs="gaussian"):
        self.y=y
        self.x=x
        self.obs=obs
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

    def sigma(self,params):
        return np.sqrt(np.exp(params['log_sigma2']))

    def compute_y_centered(self,params, y=None, x=None):
        if y is None:y = self.y
        if x is None:x = self.x
        if x is not None:
            y_centered = y - (params['alpha'] + params['beta'] * x)
        else:
            y_centered = y - params['alpha']
        return y_centered

    def nu(self, params):
        if self.obs == "gaussian":
            return None
        return 2+np.exp(params['log_nu'])

    def obs_log_prior(self, params):
        """
        Calcule le log-prior pour le paramètre de queue lourde nu. 
        On veut une valeur raisonnable pour nu, si nu est égale à 500 ou plus, 
        on considère que la distribution est gaussienne. 
        Donc on veut limiter la valeur de nu On utilise une distribution gamma pour le log-prior de nu, avec un paramètre de forme a=2 et un paramètre d'échelle scale=0.1. 
        Cela donne une distribution qui favorise les valeurs plus petites de nu, mais permet également des valeurs plus grandes.
        """
        if self.obs=="gaussian":
            return 0
        nu = self.nu(params)
        return np.log(nu-2) + gamma.logpdf(nu, a=2, scale=10) # Juárez et Steel (2010)
        

    def log_likelihood(self, params, M, rng, resampling="multinomial"):
        if not self.is_valid(params):
            return -np.inf
        y_centered = self.compute_y_centered(params)
        sigma = self.sigma(params)
        nu = self.nu(params)
        m_h = self.transition(params)
        initial_mean, initial_std = self.initial_distribution(params)
        log_likelihood, _, _,_ = bootstrap_filter(y_centered, sigma, initial_mean, initial_std, m_h, M, nu=nu, resampling=resampling, rng=rng)
        return log_likelihood

    def run_filter(self, params, M, rng, resampling="multinomial", y=None, x=None):
        y_centered = self.compute_y_centered(params, y=y, x=x)
        sigma = self.sigma(params)
        nu = self.nu(params)
        m_h = self.transition(params)
        initial_mean, initial_std = self.initial_distribution(params)
        log_likelihood, increments, h, pit = bootstrap_filter(y_centered, sigma, initial_mean, initial_std, m_h, M, nu=nu, resampling=resampling, rng=rng)
        return log_likelihood, increments, h, pit

class BasicSV(SVModel):

    def is_valid(self,params):
        return abs(params['phi']) < 1 

    def log_prior(self,params):
        log_prior = 0
        if not self.is_valid(params):
            return -np.inf
        for param in params:
            if param == 'log_nu':
                log_prior +=self.obs_log_prior(params)
            else:
                log_prior += -(params[param]**2)/200
        return log_prior

    def transition(self,params):
        return mh_sv_basic(params['mu'], params['phi'])

    def initial_distribution(self,params):
        mean = params['mu']
        std = self.sigma(params)/np.sqrt(1-params['phi']**2)
        return mean, std

class SemiparametricSV(SVModel):
    def __init__(self, y, knots, lam, initial_mean, initial_std, x=None, obs="gaussian"):
        super().__init__(y, x, obs)
        self.knots = knots
        self.K = K_gen(knots)
        self.lam = lam
        self.initial_mean = initial_mean
        self.initial_std = initial_std

    def is_valid(self,params):
        spline = Spline(params['g'], self.knots)
        left_slope, right_slope = spline.get_slopes_ext()
        return abs(left_slope) <= 1 and abs(right_slope) <= 1

    def log_prior(self,params):
        log_prior = 0
        if not self.is_valid(params):
            return -np.inf
        for param in params:
            if param == 'g':
                log_prior += -0.5 * self.lam * params['g'].T @ self.K @ params['g']
            elif param == 'log_nu':
                log_prior +=self.obs_log_prior(params)
            else:
                log_prior += -(params[param]**2)/200
        return log_prior

    def transition(self,params):
        return Spline(params['g'], self.knots)

    def initial_distribution(self,params):
        return self.initial_mean, self.initial_std

