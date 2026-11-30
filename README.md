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
   - Weigh (log) : Pour chaque particule, on calcule $log(p(y_t | \tilde{h_t}^{(i)}))$. On sait que $y_t = \alpha + \exp(h_t/2) v_t$ donc $\mathbb{E}(y_t | h_t) = \alpha$.
     $Var(y_t | h_t) = \exp(h_t)$. Donc $p(y_t | h_t) = \dfrac{1}{\sqrt{2\pi e^{h_t}}} \exp(-\frac{(y_t - \alpha)^2}{2e^{h_t}}) $
   - Incréments de vraisemblance : $p(y_t | y_{1:t−1}) ≈ (1/M) Σ_i w_t⁽ⁱ⁾$ (on passe en log dans le code). C'est la densité de l'observation du jour. Cela mesure à quel point le model s'attendait-il au rendement observé aujourd'hui. Dans le code on utilise un trick pour ne pas qu'on ai d'overflow : on soustrait par le poids maximum dans l'exponentielle et on l'additionne en dehors du log car l'exponentielle ne peut pas calculer des valeurs avec de gros exposants, même si le resultat finale est petit.
   - Normalisation des poids : On divise chaque poids par la somme des poids (softmax). On utilise le même trick du max pour ne pas avoir d'overflow si on a des poids avec de grosses valeurs.
   - Réechantillonnage multinomial : On tire M particules selon les poids et on remplace les particules par les particules selectionnées qui repartent toutes avec un poids 1/M.
   - On stocke notre volatilité prédite comme la moyenne des particules après réechantillonnage

- Systematic Resampling : On tire un seul nombre aléatoire s entre 1 et 1/N et on compare la somme cumulative de nos poids à s+(i-1)/N. Si notre cumsum[j] est supérieur à s+(i-1)/N, on définit sauvegarde l'indice j, et on avance i. Sinon on fait l'inverse. Les particules résultantes ne sont pas indépendantes car on tire qu'1 seul nombre et le reste des positions est deterministe. La compléxité est O(N) alors que en multinomial on est en O(NlogN). La variance est généralement plus faible.

On calcule la log likelihood comme la somme des incréments : $p(y_1, …, y_T) = p(y_1) × p(y_2 | y_1) × p(y_3 | y_1, y_2) × … × p(y_T | y_1, …, y_{T−1})$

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
