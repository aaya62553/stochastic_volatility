# Implementation of a semiparametric Stochastic Volatility model

This repository tries to compare a basic stochastic volatility (SV) model and a semiparametric SV model using sequential Monte Carlo algorithm and particle Markov chain Monte carlo methods. We implemented the model proposed by [Wang & Lou (2023)](https://doi.org/10.1016/j.econmod.2023.106287) (_Sequential Bayesian analysis for semiparametric stochastic volatility model with applications_) and tried to add some extensions.

## 1. Context

### 1.1 Data Generating Process

To test our model, we want to generate data so that we can observe the true volatility and compare with the volatility we predict.

We can model a return equation :
$y_t = \alpha + \beta x_t + \exp(h_t/2) v_t$

with :

- $\alpha$ : mean of returns (ex : 0.01, ie 1% of daily return)
- $x_t \sim \mathcal{U}(-0.05,0.05)$
- $\beta$ : Coefficient of sensitivity to $x_t$ (ex : 0.9). Increasing this coeff increase the variance of the observed return y.
- $\exp(h_t/2) v_t$ : Stochastic volatility component with $v_t \sim \mathcal{N}(0,1)$

We can then model the volatility $h_t$ using an AR(1) process :

$h_{t+1} = \mu (1-\phi) + \phi h_t + \sigma w_t$

where :

- $\mu$ : long term mean
- $\phi$ : return to mean speed, if $\phi \rightarrow 0$, we return very fast to the mean, if $\phi \rightarrow 1$ we return to the mean more slowly
- $w_t \sim \mathcal{N}(0,1)$

In our case, we replace $\mu = \mu(h_t) = -10 +1.5 cdf(.)$ => The mean depend on the current volatility state.

- $cdf$ if the cumulative distribution function of the gaussian law.
- When volatility is low (ie $h_t \to -\infty$) cdf tends to 0 so the target mean is $\mu(h_t) = -10$
- When volatility is high (ie $h_t \to \infty$) cdf tends to 1 so the target mean is $\mu(h_t) = -10+1.5 = -8.5$
- On the numerator of the cdf, we have $h_t - (-9.25)$ so when cdf is -9.25, we have cdf(0) = 0.5 so $\mu(-9.25) = 10+1.5\times 0.5 = -9.25$
- On the denominator of the cdf, we have $ 0.5 \sigma / \sqrt{(1-\phi ^2)}$
  - For an AR(1) stationary process : $h_{t+1} = c + \phi h_t + \sigma Z_t$. The variance is $Var(h_t) = \dfrac{\sigma ^2}{1-\phi^2}$ so $\sigma_h = \dfrac{\sigma}{\sqrt{1-\phi^2}}$
  - We multiply by 0.5 so that the entry variable of the cdf is dimensionless

To simulate data, we can iterate T times. First we start at $h_0 = \mu$. We compute $y_0$ and we can use our transition to compute $h_{t+1}$.

### 1.2 Bootstrap Filter

1. Initialisation :
   - We initialise a weights vector (size M), increments (T), volatility (T) and we initialise the particules with a gaussian distribution (size M).

2. Iterations $t=0,...,T$ :
   - Propagation : Each particle Chaque particule advance using the transition transition : $\tilde{h_t}^{(i)} = m_h(h_{t-1}^{(i)}) + \sigma w_t$.
   - Weight (log) : For each particle, we compute $log(p(y_t | \tilde{h_t}^{(i)}))$. We know that $y_t = \alpha + \exp(h_t/2) v_t$ so $\mathbb{E}(y_t | h_t) = \alpha$.
     $Var(y_t | h_t) = \exp(h_t)$. Thus, $p(y_t | h_t) = \dfrac{1}{\sqrt{2\pi e^{h_t}}} \exp(-\frac{(y_t - \alpha)^2}{2e^{h_t}}) $
   - Likelihood increments : $p(y_t | y_{1:t−1}) ≈ (1/M) Σ_i w_t⁽ⁱ⁾$. It is the density of the observation of the day.
   - Weights normalisation : We divide each weights by the sum of the weights (softmax).
   - Multinomial resampling : We draw $M$ particles according to the weights and we replace the particles by the selected ones and with a weight of $1/M$.
   - (Systematic Resampling) : We draw a random number $s$ between 1 and 1/N and we compare the cumulative sum of the weights to $s+(i-1)/N$. If cumsum[j] is greater than $s+(i-1)/N$, we save index j et we increase i. Else, we do the opposite. The difference with multinomial is that particles are no longer independant because we draw only 1 random number and the rest is deterministic. The complexity is $\mathcal{O}(N)$ compared to multinomial which is $\mathcal{O}(NlogN)$.
   - We store the predicted volatility as the mean of the particles after resampling.

We can compute the (log) likelihood as the (sum) product of the likelihood increments : $p(y_1, …, y_T) = p(y_1) × p(y_2 | y_1) × p(y_3 | y_1, y_2) × … × p(y_T | y_1, …, y_{T−1})$

### 1.3 PMMH basic SV

We initialise the parameters $\theta = (\alpha, \beta, \mu, \phi, \log(\sigma^2))$. We compute the likelihood using the boostrap filter on $\theta_0$.
The priors are $\alpha, \beta, \phi, \log(\sigma^2) \sim \mathcal{N}(0,100)$ so the joint log prior is proportional to $− (α² + β² + μ² + φ² + (log σ²)²) / 200$

For each iteration, we add some noise to the parameters (random walk) and we reestimate the likelihood with the filter.
The acceptance rate is:

$\alpha(\theta^*, \theta) = \min\left(\frac{p(\theta^*)p(y_t \mid \theta^*)q(\theta, \theta^*)}{p(\theta)p(y_t \mid \theta)q(\theta^*, \theta)}, 1\right)$.

The $q$ are Gaussians, thus symmetric, so we can simplify the ratio. In log, we have:

$\log(\alpha(\theta^*, \theta)) = \log(p(\theta^*)) + \log(p(y_t \mid \theta^*)) - \log(p(\theta)) - \log(p(y_t \mid \theta))$.

### 1.4 PMMH semi-parametric SV

1. Initialisation

- We initialise the parameters $\theta = (\alpha, \beta, \log(\sigma^2), g)$.
- We compute the likelihood using the boostrap filter on $\theta_0$.
- The priors are : $\alpha, \beta, \log(\sigma^2) \sim \mathcal{N}(0,100)$. Moreover, the paper defines the prior of g as being proportional to $\exp(-0.5 \lambda g^T K_{ncs}g)$, with $K_{ncs} = QR^{-1}Q^T $ with $Q$ and $R$ define as in the function `Q_R_gen`. So the joint log prior is proportional to $− (α² + β² + (log σ²)²) / 200 -0.5 \lambda g^T K_{ncs}g $.

2. Iterations

We splits the proposal into 2 blocks :

- In the first block, we propose only $\alpha$ and $\beta$ by adding some noise (basic    random walk). The acceptance rate is:

  $\alpha(\theta^*, \theta) = \min\left(\frac{p(\theta^*)p(y_t \mid \theta^*)q(\theta, \theta^*)}{p(\theta)p(y_t \mid \theta)q(\theta^*, \theta)}, 1\right)$.

  The $q$ are Gaussians, thus symmetric, so we can simplify the ratio. In log, we have:

  $\log(\alpha(\theta^*, \theta)) = \log(p(\theta^*)) + \log(p(y_t \mid \theta^*)) - \log(p(\theta)) - \log(p(y_t \mid \theta))$.
- In the second block, we propose $\log(\sigma^2)$ and $g$. For $\log(\sigma^2)$, we do a random walk. For $g$, we define $\tilde{g} = g + \epsilon$ with $\epsilon = \sigma_e \sum_i v_i Z_i \dfrac{1}{\sqrt{\mu_i}}$ with $v_i$ = eigenvector i of $K_{ncs}$, $\mu_i$ = eigenvalue i of $K_{ncs}$, $Z_i\sim \mathcal{N}(0,1)$, and $\sigma_e$ which permits to control the step size. The matrix $K_{ncs}$ is of rank K-1 and size K+1 so we have 2 eigenvalues equal to 0. In this case, we do not divide by the ev and we multiply by a different coefficient that we can adapt.
- Why we do not update $\sigma$ in the first block ? $\sigma$ and $g$ are connected, everything that the cubic spline does not explain in $h$ dynamic is absorbed by the noise. If the split does not captures the step, the jumps between regimes must be explain by bigger shocks which means a bigger $\sigma$. For example, in the case of the basic SV model, the long term variance of $h$ is $σ²/(1−φ²)$. Taking $φ = 0.90$ and $σ = 0.30$, we obtain 0.47. With $φ = 0,95$ a,d $σ = 0,21$, we obtain the same value. The two describe a log volatility which changes with the same magnitude : A more persistant dynamic with smaller shocks or the opposite. The posterior distribution has a shape of a narrow and inclined ridge: the plausible zone is long in one direction and very short in the other.
If we propose in differents blocks, we will have steps in a form of stairs along the ridge. The more the correlation is high, the more the ridge will be narrow and "stairs" will be small which will make convergence slower. If we propose together, we will have steps in the form of a straight line and we only accept if the line is along the correlation.


## 2. Results


## Installation :

```
pip install -e .
```

## Arborescence

```
sv-spline/
├── pyproject.toml
├── src/sv_spline/
│ ├── spline.py # nœuds, Q, R, K_ncs, évaluation, pentes aux bords
│ ├── transitions.py # construction des m_h : droite, spline, vraie m_h du DGP
│ ├── filter.py # filtre bootstrap, méthodes de rééchantillonnage
│ ├── models.py # SV basique, SV semi-paramétrique
│ ├── proposals.py # marche aléatoire, proposition de g
│ ├── pmmh.py # l'échantillonneur générique
│ ├── simulation.py # DGP
│ ├── data.py # chargement du Bitcoin, calcul des rendements
│ └── diagnostics.py # taux, traces, IMSE ...
├── tests/
├── experiments/ # un script par expérience
├── notebooks/ # exploration et figures uniquement
├── data/ # données Bitcoin etc.
└── results/
```
