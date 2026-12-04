from abc import ABC, abstractmethod
import numpy as np

from .spline_optimized import K_decomp


class Proposal(ABC):
    def __init__(self, keys):
        self.keys = list(keys)

    @abstractmethod
    def propose(self, params, rng):
        pass

    def log_q_ratio(self, current, candidate):
        return 0.0

    def adapt(self, params, accepted):
        pass


class RandomWalk(Proposal):
    def __init__(self, keys, scale):
        super().__init__(keys)
        self.scale = scale
        self._keys_tuple = tuple(keys)
        self._scale_arr = np.array([scale[k] for k in self._keys_tuple], dtype=np.float64)
        self._n_keys = len(self._keys_tuple)

    def propose(self, params, rng):
        candidate = params.copy()
        noise = rng.normal(0.0, 1.0, size=self._n_keys) * self._scale_arr
        for idx, key in enumerate(self._keys_tuple):
            candidate[key] = params[key] + float(noise[idx])
        return candidate


class GProposal(Proposal):
    def __init__(self, K, kernel_width, sigma_e):
        super().__init__(keys=["g"])
        self.eigenvalues, self.eigenvectors = K_decomp(K)
        self.kernel_width = float(kernel_width)
        self.sigma_e = float(sigma_e)
        self._n = len(self.eigenvalues)

        scales = np.where(
            self.eigenvalues <= 1e-8,
            self.kernel_width,
            self.sigma_e / np.sqrt(np.maximum(self.eigenvalues, 1e-8)),
        )
        self._step_matrix = np.ascontiguousarray(self.eigenvectors * scales[None, :], dtype=np.float64)

    def propose(self, params, rng):
        g = params["g"]
        coeff = rng.normal(0.0, 1.0, size=self._n)
        candidate = params.copy()
        candidate["g"] = g + self._step_matrix @ coeff
        return candidate


class Composite(Proposal):
    def __init__(self, proposals):
        keys = []
        for proposal in proposals:
            keys.extend(proposal.keys)
        super().__init__(keys)
        self.proposals = list(proposals)

    def propose(self, params, rng):
        candidate = params.copy()
        for proposal in self.proposals:
            candidate = proposal.propose(candidate, rng)
        return candidate

    def log_q_ratio(self, current, candidate):
        log_q = 0.0
        for proposal in self.proposals:
            log_q += proposal.log_q_ratio(current, candidate)
        return log_q

    def adapt(self, params, accepted):
        for proposal in self.proposals:
            proposal.adapt(params, accepted)
