# Implementation of a semiparametric Stochastic Volatility model

This repository compares a basic stochastic volatility (SV) model with a semiparametric SV model, both estimated with a bootstrap particle filter (sequential Monte Carlo) inside a particle marginal Metropolis–Hastings (PMMH) sampler. We implemented the model proposed by [Wang & Lou (2023)](https://doi.org/10.1016/j.econmod.2023.106287) (_Sequential Bayesian analysis for semiparametric stochastic volatility model with applications_) and added a few extensions (Student-t observation noise, systematic resampling, application to Bitcoin returns).

The idea in one sentence: in the basic SV model the log-volatility follows a linear AR(1), $h_{t+1} = \mu + \phi(h_t - \mu) + \sigma w_t$. In the semiparametric version, the linear mean function $m_h(h_t) = \mu + \phi(h_t - \mu)$ is replaced by a natural cubic spline $m_h(h_t)$ that is estimated from the data. This lets the dynamics of the volatility depend on its current level (e.g. different persistence in calm and in turbulent regimes).


## 1. Context

### 1.1 Data Generating Process

To test the models, we first simulate data, so that we can observe the true volatility and compare it with the volatility we estimate.

The return equation is:
$y_t = \alpha + \beta x_t + \exp(h_t/2) v_t$

with:

- $\alpha$: mean of returns (e.g. 0.01, i.e. 1% daily return)
- $x_t \sim \mathcal{U}(-0.05,0.05)$: an exogenous regressor
- $\beta$: sensitivity to $x_t$ (e.g. 0.9). Increasing this coefficient increases the variance of the observed return $y$.
- $\exp(h_t/2) v_t$: stochastic volatility component with $v_t \sim \mathcal{N}(0,1)$

The log-volatility $h_t$ follows an AR(1) process:

$h_{t+1} = \mu (1-\phi) + \phi h_t + \sigma w_t$

where:

- $\mu$: long-term mean
- $\phi$: persistence. If $\phi \rightarrow 0$, we return to the mean very fast; if $\phi \rightarrow 1$, we return to the mean slowly.
- $w_t \sim \mathcal{N}(0,1)$

In the DGP, we replace the constant $\mu$ by a level-dependent mean $\mu(h_t) = -10 + 1.5\,\Phi\left(\dfrac{h_t + 9.25}{0.5\,\sigma/\sqrt{1-\phi^2}}\right)$, so the true transition is

$m_h(h_t) = \mu(h_t)(1-\phi) + \phi h_t$

This gives a non-linear (S-shaped) transition that a linear AR(1) cannot capture, which is exactly what the spline should recover.

- $\Phi$ is the cumulative distribution function of the standard Gaussian.
- When volatility is low ($h_t \to -\infty$), $\Phi \to 0$ so the target mean is $\mu(h_t) = -10$.
- When volatility is high ($h_t \to \infty$), $\Phi \to 1$ so the target mean is $\mu(h_t) = -10+1.5 = -8.5$.
- In the numerator we have $h_t - (-9.25)$, so at $h_t = -9.25$ we get $\Phi(0) = 0.5$ and $\mu(-9.25) = -10+1.5\times 0.5 = -9.25$: it is the centre of the transition.
- In the denominator we have $0.5\, \sigma / \sqrt{1-\phi ^2}$:
  - For a stationary AR(1) $h_{t+1} = c + \phi h_t + \sigma Z_t$, the variance is $Var(h_t) = \dfrac{\sigma ^2}{1-\phi^2}$, so $\sigma_h = \dfrac{\sigma}{\sqrt{1-\phi^2}}$.
  - Dividing by $\sigma_h$ makes the input of the cdf dimensionless, and the factor 0.5 makes the transition sharper (it happens over about one standard deviation of $h$).

To simulate data, we iterate $T$ times: we draw $h_0$ from the stationary distribution around $\mu$, compute $y_0$, and use the transition to compute $h_{1}$, and so on.

The default values used in `experiments/simulation_single.py` are $\alpha = 0.01$, $\beta = 0.9$, $\sigma = 0.25$, $\phi = 0.7$, $\mu = -9.25$, $T = 1000$.

### 1.2 Bootstrap Filter

The filter estimates the hidden volatility path and, more importantly for PMMH, an unbiased estimate of the likelihood $p(y_{1:T} \mid \theta)$.

1. Initialisation:
   - We initialise a weights vector (size $M$), the likelihood increments (size $T$), the filtered volatility (size $T$), and we draw the $M$ initial particles from a Gaussian distribution (the stationary distribution of $h$ for the basic model).

2. Iterations $t=0,...,T$:
   - Propagation: each particle moves forward with the transition: $\tilde{h_t}^{(i)} = m_h(h_{t-1}^{(i)}) + \sigma w_t$.
   - Weights (log): for each particle, we compute $\log p(y_t | \tilde{h_t}^{(i)})$. Since $y_t = \alpha + \exp(h_t/2) v_t$, we have $\mathbb{E}(y_t | h_t) = \alpha$ and $Var(y_t | h_t) = \exp(h_t)$. Thus $p(y_t | h_t) = \dfrac{1}{\sqrt{2\pi e^{h_t}}} \exp\left(-\dfrac{(y_t - \alpha)^2}{2e^{h_t}}\right)$.
   - Likelihood increment: $p(y_t | y_{1:t−1}) ≈ \frac{1}{M} \sum_i w_t^{(i)}$. It is the predictive density of the observation of the day.
   - Weights normalisation: we divide each weight by the sum of the weights (a softmax on the log-weights, for numerical stability).
   - Multinomial resampling: we draw $M$ particles according to the weights, replace the particles by the selected ones, and reset the weights to $1/M$.
   - (Systematic resampling): we draw a single random number $s \sim \mathcal{U}(0, 1/M)$ and compare the cumulative sum of the weights to $s+(i-1)/M$. While cumsum[j] is greater than $s+(i-1)/M$, we keep index $j$ and increase $i$; otherwise we increase $j$. The difference with multinomial resampling is that the selected particles are no longer independent, because we only draw one random number and the rest is deterministic. It also has lower variance, and the complexity is $\mathcal{O}(M)$ instead of $\mathcal{O}(M\log M)$.
   - We store the filtered volatility as the mean of the particles after resampling.

The log-likelihood is the sum of the log increments: $p(y_1, …, y_T) = p(y_1) × p(y_2 | y_1) × p(y_3 | y_1, y_2) × … × p(y_T | y_1, …, y_{T−1})$

The filter is compiled with Numba, which makes PMMH runs with thousands of iterations and particles feasible.

**Student-t extension.** With `obs="student"`, $v_t$ follows a Student-t distribution with $\nu > 2$ degrees of freedom, rescaled to unit variance. The only change in the filter is the observation density. $\nu$ is parametrised as $\nu = 2 + \exp(\log\nu)$, with a Gamma(2, 10) prior on $\nu$ (Juárez & Steel, 2010). Heavy tails are useful for Bitcoin, where some daily returns are far too large for a Gaussian.

### 1.3 PMMH basic SV

We initialise the parameters $\theta = (\alpha, \beta, \mu, \phi, \log(\sigma^2))$ and compute the likelihood with the bootstrap filter at $\theta_0$.
The priors are $\alpha, \beta, \mu, \phi, \log(\sigma^2) \sim \mathcal{N}(0,100)$ (with $|\phi| < 1$), so the joint log prior is proportional to $− (α² + β² + μ² + φ² + (\log σ²)²) / 200$.

At each iteration, we add some Gaussian noise to the parameters (random walk) and re-estimate the likelihood with the filter.
The acceptance probability is:

$\alpha(\theta^*, \theta) = \min\left(\frac{p(\theta^*)p(y_{1:T} \mid \theta^*)q(\theta, \theta^*)}{p(\theta)p(y_{1:T} \mid \theta)q(\theta^*, \theta)}, 1\right)$.

The proposals $q$ are Gaussian, thus symmetric, so they cancel out. In log, we have:

$\log(\alpha(\theta^*, \theta)) = \log(p(\theta^*)) + \log(p(y_{1:T} \mid \theta^*)) - \log(p(\theta)) - \log(p(y_{1:T} \mid \theta))$.

Even though the likelihood is only estimated by the filter, PMMH still targets the exact posterior because the estimator is unbiased (Andrieu, Doucet & Holenstein, 2010). The number of particles $M$ mostly affects how "sticky" the chain is.

### 1.4 PMMH semi-parametric SV

1. Initialisation

- We initialise the parameters $\theta = (\alpha, \beta, \log(\sigma^2), g)$, where $g$ is the vector of the values of the spline $m_h$ at the $K$ knots.
- The knots are equally spaced between the 1% and 99% quantiles of the volatility filtered by the basic SV model, and $g$ is initialised on the basic AR(1) line: $g_0 = \mu(1-\phi) + \phi \cdot \text{knots}$. So the semiparametric model starts from the basic one.
- Outside the knots, the spline is extended linearly, and we require the slopes at the edges to be smaller than 1 in absolute value so that the process stays stationary.
- We compute the likelihood with the bootstrap filter at $\theta_0$.
- The priors are: $\alpha, \beta, \log(\sigma^2) \sim \mathcal{N}(0,100)$. Moreover, the paper defines the prior of $g$ as proportional to $\exp(-0.5 \lambda g^T K_{ncs}g)$, with $K_{ncs} = QR^{-1}Q^T $ and $Q$, $R$ defined as in `Q_R_gen` (`spline.py`). This penalises the curvature of the spline: a large $\lambda$ pushes $m_h$ towards a straight line. So the joint log prior is proportional to $− (α² + β² + (\log σ²)²) / 200 -0.5 \lambda g^T K_{ncs}g $.

2. Iterations

We split the proposal into 2 blocks:

- In the first block, we propose only $\alpha$ and $\beta$ by adding some noise (basic random walk). The acceptance probability is the same as above:

  $\log(\alpha(\theta^*, \theta)) = \log(p(\theta^*)) + \log(p(y_{1:T} \mid \theta^*)) - \log(p(\theta)) - \log(p(y_{1:T} \mid \theta))$.
- In the second block, we propose $\log(\sigma^2)$ and $g$ together. For $\log(\sigma^2)$, we do a random walk. For $g$, we define $\tilde{g} = g + \epsilon$ with $\epsilon = \sigma_e \sum_i v_i Z_i \dfrac{1}{\sqrt{\mu_i}}$, where $v_i$ is the $i$-th eigenvector of $K_{ncs}$, $\mu_i$ the $i$-th eigenvalue, $Z_i\sim \mathcal{N}(0,1)$, and $\sigma_e$ controls the step size. In other words, the noise follows the shape of the prior: smooth directions move a lot, wiggly directions move little. The matrix $K_{ncs}$ has size $K$ and rank $K-2$, so 2 eigenvalues are equal to 0 (they correspond to straight lines, which are not penalised). For these, we do not divide by the eigenvalue and we multiply by a separate coefficient (`kernel_width`) that we can tune.
- Why don't we update $\sigma$ in the first block? $\sigma$ and $g$ are strongly linked: everything the spline does not explain in the dynamics of $h$ is absorbed by the noise. If the spline does not capture a jump between regimes, the jump has to be explained by bigger shocks, i.e. a bigger $\sigma$. For example, in the basic SV model the long-term variance of $h$ is $σ²/(1−φ²)$. Taking $φ = 0.90$ and $σ = 0.30$, we obtain 0.47. With $φ = 0.95$ and $σ = 0.21$, we obtain the same value. Both describe a log-volatility that moves with the same magnitude: a more persistent dynamic with smaller shocks, or the opposite. The posterior therefore looks like a narrow, inclined ridge: the plausible zone is long in one direction and very short in the other.
If we propose the parameters in different blocks, the chain moves along the ridge like a staircase. The higher the correlation, the narrower the ridge and the smaller the "stairs", which makes convergence slow. If we propose them together, the chain can move along a diagonal and follow the correlation directly.

### 1.5 Evaluation

To compare the two models we look at:

- **The estimated transition $m_h$**, with a posterior band for the spline (`compare_mh.png`, `mh_band_semi.png`). On simulated data we can compare it with the true $m_h$ and compute an IMSE.
- **Out-of-sample log score**: we run the filter on the full series with the posterior mean of the parameters, and sum the log predictive densities $\log p(y_t | y_{1:t-1})$ over the test period. Higher is better.
- **PIT (probability integral transform)**: $u_t = F(y_t | y_{1:t-1})$. If the model is well specified, the $u_t$ are i.i.d. uniform. We test uniformity with a Kolmogorov–Smirnov test, and independence with Ljung–Box tests on the PIT and on the squared PIT (the latter detects leftover volatility clustering).
- **MCMC diagnostics**: trace plots and acceptance rates per block.

## 2. Results

All figures and tables are in `results/`. One folder per experiment, each with the same set of plots (`data_*.png`: filtered volatility, `trace_*.png`: MCMC traces, `pit_*.png`: PIT histograms, `compare_mh.png`, `mh_band_semi.png`) and an `oos_comparison.csv` table.

### 2.1 Simulated data

![m_h on simulated data](results/simulation_single/compare_mh.png)

On the simulated series ($T = 1000$), the spline picks up the S-shape of the true transition, while the basic SV can only fit a straight line through it. The spline tends to exaggerate the S a bit (the transition is steeper than the true one) and drifts away at the edges, where there are few observations.

### 2.2 Bitcoin

We use daily BTC/USD log returns from 2014 (`data/btc-usd-max.csv`), trained on 2014–2020 and tested from 2021-01-01 onwards.

![m_h on Bitcoin](results/simulation_bitcoin/compare_mh.png)

The estimated spline is close to the AR(1) line, with a slight S-shape around $h \approx -8$: the data does not strongly support a non-linear transition.

Out-of-sample results (test period from 2021):

| Model | Noise | Log score | KS p-value | LB p-value (PIT) | LB p-value (PIT²) |
|---|---|---|---|---|---|
| Basic SV | Gaussian | **4073.9** | 0.004 | 0.76 | 2e-6 |
| Semiparametric SV | Gaussian | 4068.6 | 0.006 | 0.77 | 3e-6 |
| Basic SV | Student-t | **4103.6** | 0.012 | 0.73 | 0.008 |
| Semiparametric SV | Student-t | 4099.0 | 0.003 | 0.73 | 0.004 |

What we take from this:

- The semiparametric model does **not** improve the out-of-sample log score on Bitcoin: the basic SV is about 5 points better in both cases. The extra flexibility of the spline does not pay off here.
- Switching to **Student-t noise helps much more** (around +30 log score for both models) and makes the PIT closer to uniform: heavy tails matter more than the shape of $m_h$ for this series.
- No model passes all the tests: the PIT is not exactly uniform and the squared PIT is still autocorrelated, so some volatility dynamics in the test period are not captured.

### 2.3 Sensitivity to the spline settings

`experiments/sensitivity_bitcoin.py` re-estimates the Gaussian semiparametric model on Bitcoin for $K \in \{4, 6, 8, 12\}$ knots and $\lambda \in \{0.001, 0.01, 0.1, 1\}$ (`results/sensitivity_bitcoin.csv`).

The out-of-sample log score stays between 4065 and 4071 in all configurations (best: $K = 8$), still below the basic SV (4073.9). For small $\lambda$ the results are identical, meaning the smoothing prior has almost no effect compared to the likelihood. The acceptance rate of the $g$ block stays between 11% and 19%. So the conclusion above does not depend on the choice of $K$ or $\lambda$.

## 3. Usage

### Installation

```
pip install -e .
```

(Python ≥ 3.10; dependencies are listed in `pyproject.toml`.)

### Running the experiments

The scripts are meant to be run from the root of the repository:

```
python experiments/simulation_single.py          # simulated data, basic vs semiparametric
python experiments/simulation_bitcoin.py         # Bitcoin, Gaussian noise
python experiments/simulation_bitcoin_student.py # Bitcoin, Student-t noise
python experiments/sensitivity_bitcoin.py        # grid over K and lambda (needs simulation_bitcoin first)
python experiments/simulation_assets.py          # Bitcoin, Brent oil, TTF gas x Gaussian/Student-t (12 fits)
python experiments/simulation_assets.py _corr    # same with correlated PMMH (other variants: 1, _adapt, _corr_adapt)
python experiments/paper_table1.py               # replication of Wang & Lou, Table 1 (phi from 0.7 to 0.95)
python experiments/paper_table2.py --n-jobs 4    # replication of Table 2 (100 simulated datasets)
python experiments/paper_bitcoin.py              # replication of Tables 3-4 and Figures 2-4 (Bitcoin)
```

Each script saves its plots, an `oos_comparison.csv` table and a `.pkl` with the full PMMH output in `results/<experiment>/`. The main settings (number of particles `M`, warm-up and iterations, number of knots `K`, `lam`, step sizes) are defined at the top of each script.

### Notebooks

The notebooks read the saved results; they do not re-run the long experiments (except `pgibbs.ipynb`, see below). Run them from `notebooks/` after the corresponding scripts.

| Notebook | What you will find |
|---|---|
| `final_results_sv_spline.ipynb` | **Start here.** Main analysis of the project: role of each parameter, detailed Bitcoin study (convergence, $m_h$, out-of-sample tests, why the PIT² test fails, sensitivity to $K$ and $\lambda$), then the 12 fits (3 assets × Gaussian/Student × basic/spline). Log-score gaps with their noise band, calibration tests, acceptance rates and ESS, and robustness of the conclusions across the sampler variants (`assets`, `assets1`, `assets_corr`, `assets_corr_adapt`). |
| `results_sv_spline.ipynb` | Earlier version of the notebook above, on the `results/assets/` runs only. Also checks whether the fitted spline really departs from a straight line, and how the residual variance drifts year by year. |
| `paper_comparison.ipynb` | Our numbers next to Wang & Lou (2023): Table 1 (several $\phi$), Table 2 (100 replications), Tables 3-4 on Bitcoin, and the variability of the particle filter. |
| `pgibbs.ipynb` | Particle Gibbs (conditional SMC with ancestor sampling, `src/sv_spline/pgibbs.py`) for the basic SV model, as a cross-check of PMMH. Coverage test on simulated data, convergence from far starting points, same parameters and same out-of-sample score as PMMH on the 3 assets, and mixing (autocorrelation, time per iteration). Its runs are cached in `results/pgibbs/`. |
| `correlated_pmmh_adapt.ipynb` | Small utility notebook: chooses the correlation $\rho$ of correlated PMMH (spread of the log-likelihood change for several $\rho$), and compares acceptance rates and ESS across the sampler variants. |

### Minimal example

```python
import numpy as np
from sv_spline.simulation import data_generating_process
from sv_spline.models import BasicSV
from sv_spline.proposals import RandomWalk
from sv_spline.pmmh import run_pmmh
from sv_spline.diagnostics import posterior_params

rng = np.random.default_rng(0)
y, h, x, mh_true = data_generating_process(T=1000, rng=rng)

model = BasicSV(y=y, x=x)
blocks = [RandomWalk(keys=["alpha", "beta", "mu", "phi", "log_sigma2"],
                     scale={"alpha": 3e-4, "beta": 0.01, "mu": 0.05, "phi": 0.01, "log_sigma2": 0.05})]
res = run_pmmh(model, {"alpha": 0.0, "beta": 0.0, "mu": -9.0, "phi": 0.9, "log_sigma2": -2.0},
               blocks, n_warmup=500, n_iter=1000, M=1000, rng=rng)
print(posterior_params(res))
```

## Repository structure

```
stochastic_volatility/
├── pyproject.toml
├── src/sv_spline/
│   ├── spline.py        # knots, Q, R, K_ncs, spline evaluation, edge slopes
│   ├── transitions.py   # m_h functions: AR(1) line, true m_h of the DGP
│   ├── filter.py        # bootstrap filter (Numba), resampling methods
│   ├── models.py        # basic SV, semiparametric SV (Gaussian or Student-t noise)
│   ├── proposals.py     # random walk, g proposal, composite blocks (optionally adaptive)
│   ├── pmmh.py          # generic PMMH sampler (optionally correlated, rho > 0)
│   ├── pgibbs.py        # Particle Gibbs (conditional SMC + ancestor sampling), basic SV
│   ├── simulation.py    # DGP
│   ├── data.py          # Bitcoin loading, returns, train/test split
│   └── diagnostics.py   # acceptance rates, traces, PIT, Ljung-Box, IMSE, OOS comparison
├── experiments/
│   ├── simulation_single.py, simulation_bitcoin.py, simulation_bitcoin_student.py
│   ├── sensitivity_bitcoin.py      # K x lambda grid
│   ├── simulation_assets.py        # Bitcoin / oil / gas, Gaussian and Student-t, sampler variants
│   └── paper_table1.py, paper_table2.py, paper_bitcoin.py   # replication of Wang & Lou
├── notebooks/           # analysis of the saved results (see "Notebooks" above)
├── data/
│   ├── btc-usd-max.csv                # Bitcoin prices
│   └── historique_ttf_brent_daily.csv # Brent oil (USD/bbl) and TTF gas (EUR/MWh)
└── results/
    ├── simulation_single/, simulation_bitcoin/, simulation_bitcoin_student/
    ├── assets/, assets1/, assets_corr/, assets_corr_adapt/   # 12 fits per sampler variant
    ├── paper_table1/, paper_table2/, paper_bitcoin/          # replication of the paper
    ├── pgibbs/                                               # Particle Gibbs chains
    └── sensitivity_bitcoin.csv, oos_all_runs.csv, summary_all_runs.csv
```

## References

- Wang & Lou (2023). _Sequential Bayesian analysis for semiparametric stochastic volatility model with applications_. Economic Modelling. https://doi.org/10.1016/j.econmod.2023.106287
- Andrieu, C., Doucet, A. & Holenstein, R. (2010). _Particle Markov chain Monte Carlo methods_. JRSS B.
- Juárez, M. A. & Steel, M. F. J. (2010). _Model-based clustering of non-Gaussian panel data based on skew-t distributions_. JBES.
