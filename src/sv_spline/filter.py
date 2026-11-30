import numpy as np
from scipy.stats import norm, t as student_t
from scipy.special import gammaln

def resample_particles_multinomial(particles, weights, rng):
    return rng.choice(particles, size=len(particles), p=weights)

def resample_particles_systematic(particles, weights, rng):
    N = len(particles)
    positions = (rng.random() + np.arange(N)) / N
    cumulative_sum = np.cumsum(weights)
    cumulative_sum[-1] = 1.  # avoid round-off errors
    indexes = np.searchsorted(cumulative_sum, positions, side='right', sorter=None)

    return particles[indexes]

def bootstrap_filter(y_centered, sigma, initial_mean, initial_std, m_h, M, nu=None,resampling="multinomial", rng = None):
    if rng is None:
        rng = np.random.default_rng()
    T = len(y_centered)
    increments = np.zeros(T)
    h=np.zeros(T)
    pit = np.zeros(T)
    particles = rng.normal(initial_mean, initial_std, size=M)
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) if nu is not None else 0
    for t in range(T):
        particles = m_h(particles) + rng.normal(0, sigma, size=M)
        if nu is not None:
            s = np.exp(particles/2)/np.sqrt(nu/(nu-2))
            residual = y_centered[t]/s
            pit[t] = np.mean(student_t.cdf(residual, df=nu))
            weights = c- np.log(s) - (nu+1)/2 *np.log(1+residual**2/nu)
        else:
            pit[t] = np.mean(norm.cdf(y_centered[t]/np.exp(particles/2)))
            weights = -0.5*np.log(2*np.pi) -0.5*particles - (y_centered[t])**2 / (2*np.exp(particles))
        max_weight = np.max(weights)
        exp_weights = np.exp(weights - max_weight)
        increments[t] = np.log(np.sum(exp_weights)) + max_weight - np.log(M)
        if max_weight == -np.inf or np.isnan(max_weight):
            print(f"Warning: Max weight is -inf or NaN at time {t}")
            return -np.inf, increments, h, pit
        weights = exp_weights/np.sum(exp_weights)
        h[t] = np.sum(particles * weights)
        if resampling == "multinomial":
            particles = resample_particles_multinomial(particles, weights, rng=rng)
        elif resampling == "systematic":
            particles = resample_particles_systematic(particles, weights, rng=rng)
        else:
            raise ValueError("Invalid resampling method. Choose 'multinomial' or 'systematic'.")
    log_likelihood = np.sum(increments)
    return log_likelihood, increments, h,pit