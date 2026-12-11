import math
import numpy as np
from numba import njit
from tqdm import tqdm


def csmc(y_centered, sigma, m_h, init_mean, init_std, N, h_ref, rng):  #slow version of csmc_fast
    T=len(y_centered)
    X=np.zeros((T+1,N))
    A=np.zeros((T+1,N),dtype=int)
    X[0]=rng.normal(init_mean, init_std, size=N)
    X[0,0]=h_ref[0]
    W=np.full(N,1.0/N)
    for t in range(1,T+1):
        mX=m_h(X[t-1])
        A[t,1:]=rng.choice(N,size=N-1,p=W)
        X[t,1:]=mX[A[t, 1:]]+sigma*rng.standard_normal(N -1)
        X[t,0]=h_ref[t]
        logp=np.log(W)-0.5*((h_ref[t]-mX)/sigma)**2
        p =np.exp(logp-logp.max())
        A[t, 0]=rng.choice(N,p=p/p.sum())
        logw= -0.5*X[t]-0.5*y_centered[t-1]**2*np.exp(-X[t])
        W=np.exp(logw-logw.max())
        W=W/W.sum()
    k=rng.choice(N,p=W)
    h_new=np.zeros(T+ 1)
    for t in range(T,-1,-1):
        h_new[t]=X[t, k]
        if t>0:
            k=A[t, k]
    return h_new


@njit(cache=True)#numba=compiles the function much faster/cache=keep the compiled version
def csmc_fast(y_centered,sigma, mu,phi,N,h_ref,seed):
    np.random.seed(seed)#seed comes from run_pgibbs(numba has its own random numbers)
    T=len(y_centered)
    init_std=sigma/math.sqrt(1.0-phi*phi)#std of h at the start
    X=np.zeros((T+1,N))
    A=np.zeros((T+1,N),dtype=np.int64)
    for i in range(N):
        X[0,i]=mu+init_std*np.random.standard_normal()
    X[0,0]=h_ref[0]  #particle 0=the reference path= "conditional" in cSMC
    W=np.full(N,1.0/N)
    cumW=np.empty(N)
    for t in range(1,T+1):
        mX=mu+phi*(X[t-1]- mu)#mean of h_t for each particle (AR(1) without noise)
        c= 0.0
        for i in range(N):
            c+= W[i]
            cumW[i]=c
        for i in range(1, N): #resample the N-1 free particles then move them
            a=np.searchsorted(cumW, np.random.random()*c)
            A[t,i]=min(a,N-1)
            X[t, i]=mX[A[t,i]]+sigma*np.random.standard_normal()
        X[t,0]=h_ref[t]
        logp= np.log(W)- 0.5*((h_ref[t]- mX)/sigma)**2 
        p=np.exp(logp-logp.max())#minus max=avoids numbers too big or too small
        cp=np.cumsum(p)
        A[t,0]=min(np.searchsorted(cp,np.random.random()*cp[-1]),N-1)
        logw=-0.5*X[t]-0.5*y_centered[t-1]**2*np.exp(-X[t]) #log density of y_t given h_t
        W=np.exp(logw-logw.max())
        W=W/W.sum()
    cW=np.cumsum(W)
    k=min(np.searchsorted(cW,np.random.random()*cW[-1]),N-1)#pick 1 final particle with prob W
    h_new=np.zeros(T+1)
    for t in range(T,-1,-1):#go backwards with A to rebuild the full path of particle k
        h_new[t]=X[t,k]
        if t>0:
            k=A[t,k]
    return h_new

def update_alpha(y,h,rng,prior_var=100.0):
    w=np.exp(-h[1:])#1/variance of each return
    prec=1.0/prior_var+w.sum()
    mean=(w*y).sum()/prec
    return rng.normal(mean,1.0/math.sqrt(prec))#Gaussian draw (prior N(0,100)xlikelihood)

def log_density_h(h,mu,phi,sigma):
    var0=sigma**2/(1.0-phi**2)#variance of the first h
    ll=-0.5*math.log(2*math.pi*var0)-0.5*(h[0]-mu)**2/var0
    resid=h[1:]-(mu*(1.0-phi)+phi*h[:-1])
    ll+=-0.5*len(resid)*math.log(2*math.pi*sigma**2)-0.5*np.sum(resid**2)/sigma**2
    return ll

def update_mu_phi_sigma(h,mu,phi,u,steps, rng,acc,prior_var=100.0):#u=log(sigma^2)
    def log_post(m,p,v):
        if abs(p)>=1.0:#phi must stay between -1 and 1
            return-np.inf
        log_prior=-0.5*(m**2+p**2+v**2)/prior_var
        return log_prior+log_density_h(h,m,p,math.exp(v/2))
    params=[mu,phi,u]
    current=log_post(*params)
    for j in range(3):
        proposal=list(params)
        proposal[j]+=steps[j]*rng.standard_normal()#change 1 parameter at a time
        new =log_post(*proposal)
        if math.log(rng.random())<new-current:#accept if log(U)<log ratio (Metropolis)
            params,current=proposal,new
            acc[j]+=1
    return params[0],params[1],params[2]

def log_joint(y,h,alpha,mu,phi,sigma):#logp(y,h|params) saved to check the chain
    ll_obs=np.sum(-0.5*math.log(2*math.pi)-0.5*h[1:]-0.5*(y-alpha)**2*np.exp(-h[1:]))
    return ll_obs+log_density_h(h,mu,phi,sigma)

def autocorrelation(x,max_lag=100):#autocorrelation with FFT
    x= np.asarray(x, dtype=float)-np.mean(x)
    n=len(x)
    f=np.fft.rfft(x,2*n)
    acov=np.fft.irfft(f*np.conj(f))[:n]
    return acov[:max_lag+1]/acov[0]

def run_pgibbs(model,initial_params,n_warmup,n_iter,N=100,n_inner=10,steps=None,rng=None,verbose=False):
    assert model.x is None and model.obs=="gaussian", "PG works only for the standard Gaussian SV with no x variable"
    if rng is None:
        rng=np.random.default_rng()
    y=model.y
    T=len(y)
    steps=[0.05,0.03,0.1] if steps is None else list(steps)
    alpha=initial_params["alpha"]
    mu=initial_params["mu"]
    phi=initial_params["phi"]
    u=initial_params["log_sigma2"]
    h=np.full(T+1,mu)#h flat at mu

    total=n_warmup+n_iter
    hist={k: np.empty(total) for k in ["alpha","mu","phi","log_sigma2"]}
    ll_history=np.empty(total)
    acc=np.zeros(3)
    acc_block=np.zeros(3)
    for it in tqdm(range(total), desc="Particle Gibbs", disable=not verbose):
        alpha=update_alpha(y,h,rng)
        for _ in range(n_inner):#10 small steps for mu phi sigma at each iteration
            mu,phi,u=update_mu_phi_sigma(h,mu,phi,u,steps,rng,acc)
        sigma=math.exp(u/2)
        h=csmc_fast(y-alpha,sigma,mu,phi,N,h,int(rng.integers(2**31)))#new h path new seed each time
        hist["alpha"][it], hist["mu"][it],hist["phi"][it],hist["log_sigma2"][it]=alpha,mu,phi,u
        ll_history[it]=log_joint(y,h,alpha,mu,phi,sigma)
        if it<n_warmup and (it+1)%50==0:#warm-up every 50 its change the step sizes
            rate=(acc-acc_block)/(50*n_inner)
            for j in range(3):
                if rate[j]>0.45:
                    steps[j]*=1.3
                elif rate[j]<0.2:
                    steps[j]*=0.7
            acc_block=acc.copy()
        if it==n_warmup-1:#reset the counters
            acc[:]=0
            acc_block=np.zeros(3)

    rates=acc/(n_iter*n_inner)
    return {"params_history":hist,"ll_history":ll_history,"acceptance_rates":{0:rates[0],1:rates[1],2:rates[2]},"n_warmup":n_warmup,"n_iter":n_iter,"model":model,  # same keys as the PMMH result, so we can reuse the same functions
    }