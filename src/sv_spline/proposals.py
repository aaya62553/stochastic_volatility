import math
from abc import ABC, abstractmethod
import numpy as np

from .spline import K_decomp


class Proposal(ABC):
    def __init__(self, keys):
        self.keys = keys

    @abstractmethod
    def propose(self, params, rng):
        pass

    def log_q_ratio(self, current, candidate):
        return 0

    def adapt(self, params, accepted):
        pass


class RandomWalk(Proposal):
    def __init__(self, keys, scale, adaptive=False, target_acc=None,
                 adapt_start=50, cov_start=None, chol_every=20):
        super().__init__(keys)
        self.scale = scale
        self._init_scale_arr = np.array([scale[k] for k in keys], dtype=np.float64)
        self.d = len(keys)

        self.adaptive = adaptive
        self.target_acc = target_acc if target_acc is not None else (0.44 if self.d == 1 else 0.234)
        self.adapt_start = adapt_start
        self.cov_start = cov_start if cov_start is not None else max(250, 30 * self.d)
        self.chol_every = chol_every

        self._t = 0
        self._n_acc = 0
        self._log_scale = 0.0
        self._use_cov = False
        self._mean = np.zeros(self.d, dtype=np.float64)
        self._M2 = np.zeros((self.d, self.d), dtype=np.float64)
        self._chol = np.eye(self.d, dtype=np.float64)

    def propose(self, params, rng):
        candidate = params.copy()
        z_noise = rng.normal(0.0, 1.0, size=self.d)
        if self._use_cov:
            step_z = (2.38 / math.sqrt(self.d)) * math.exp(self._log_scale) * (self._chol @ z_noise)
            noise = step_z * self._init_scale_arr
        else:
            noise = math.exp(self._log_scale) * self._init_scale_arr * z_noise

        for idx, key in enumerate(self.keys):
            candidate[key] = params[key] + float(noise[idx])
        return candidate

    def adapt(self, params, accepted):
        if not self.adaptive:
            return
        self._t += 1
        if accepted:
            self._n_acc += 1

        if self.d > 1:
            z = np.array([params[k] for k in self.keys], dtype=np.float64) / self._init_scale_arr
            delta = z - self._mean
            self._mean += delta / self._t
            self._M2 += np.outer(delta, z - self._mean)

        if self._t >= self.adapt_start:
            gamma = (self._t - self.adapt_start + 1.0) ** (-0.6)
            self._log_scale += gamma * ((1.0 if accepted else 0.0) - self.target_acc)
            self._log_scale = float(np.clip(self._log_scale, -8.0, 4.0))

        if self.d > 1 and self._t >= self.cov_start and self._n_acc >= 10 * self.d:
            if not self._use_cov:
                self._use_cov = True
                self._log_scale = 0.0
                recompute = True
            else:
                recompute = (self._t % self.chol_every == 0)

            if recompute:
                cov = self._M2 / (self._t - 1)
                cov_reg = 0.95 * cov + 0.05 * np.eye(self.d)
                self._chol = np.linalg.cholesky(cov_reg)


class GProposal(Proposal):
    def __init__(self, K, kernel_width, sigma_e, adaptive=False, target_acc=0.234, adapt_start=50):
        super().__init__(keys=["g"])
        self.eigenvalues, self.eigenvectors = K_decomp(K)
        self.kernel_width = kernel_width
        self.sigma_e = sigma_e
        scales = np.where(
            self.eigenvalues <= 1e-8,
            kernel_width,
            sigma_e / np.sqrt(np.maximum(self.eigenvalues, 1e-8)),
        )
        self._step_matrix = np.ascontiguousarray(self.eigenvectors * scales[None, :], dtype=np.float64)

        self.adaptive = adaptive
        self.target_acc = target_acc
        self.adapt_start = adapt_start
        self._t = 0
        self._log_scale = 0.0

    def propose(self, params, rng):
        g = params["g"]
        coeff = rng.normal(0, 1, size=len(g))
        candidate = params.copy()
        candidate["g"] = g + math.exp(self._log_scale) * (self._step_matrix @ coeff)
        return candidate

    def adapt(self, params, accepted):
        if not self.adaptive:
            return
        self._t += 1
        if self._t >= self.adapt_start:
            gamma = (self._t - self.adapt_start + 1.0) ** (-0.6)
            self._log_scale += gamma * ((1.0 if accepted else 0.0) - self.target_acc)
            self._log_scale = float(np.clip(self._log_scale, -5.0, 3.0))


class Composite(Proposal):
    def __init__(self, proposals):
        keys = []
        for proposal in proposals:
            keys.extend(proposal.keys)
        super().__init__(keys)
        self.proposals = proposals

    def propose(self, params, rng):
        candidate = params.copy()
        for proposal in self.proposals:
            candidate = proposal.propose(candidate, rng)
        return candidate

    def log_q_ratio(self, current, candidate):
        log_q = 0
        for proposal in self.proposals:
            log_q += proposal.log_q_ratio(current, candidate)
        return log_q

    def adapt(self, params, accepted):
        for proposal in self.proposals:
            proposal.adapt(params, accepted)
