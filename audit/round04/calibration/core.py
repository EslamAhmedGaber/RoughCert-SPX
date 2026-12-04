"""Shared pricing and bounded calibration code for Round 04."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
ROOT = ROUND.parent.parent
sys.path.insert(0, str(ROOT))
from src import bridge_rqmc as engine
from src.bs_arb import bs_call_vec

METHODS = ("ce_adapted", "ce_i_only", "leftpoint")
STRIKES = np.array([.85, .90, .95, 1., 1.05, 1.10, 1.15])
TRAIN = np.array([0, 2, 4, 6])
TEST = np.array([1, 3, 5])
LIMIT = -.97
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

@lru_cache(maxsize=4)
def grid(T, n):
    return engine.build_volterra_grid_cache(.1, T, n)

def states(model, T, n, seed, half, eta=1.9, only_energy=False, check=False):
    cache = grid(T, n)
    dw, y = engine.generate_exact_paths(cache, engine.sample_rqmc_normals(2*n, half, seed))
    if model == "rss":
        left_y = np.column_stack([np.zeros(len(y)), y[:, :-1]])
        sigma = .2 + .25 * left_y
        left_i = cache.dt * (sigma**2).sum(axis=1)
        left_j = (dw*sigma).sum(axis=1)
        yf = np.hstack([dw, y]) @ cache.A_ce_full.T
        conditional_var = np.maximum(cache.s_quad**.2 - cache.var_ce_full, 0)
        smooth_i = ((.2 + .25*yf)**2 + .25**2 * conditional_var) @ cache.w_quad
        sigma_ad = np.full_like(dw, .2)
        for i in range(1, n):
            yc = dw[:, :i] @ cache.causal_weights_dw[i].T + y[:, :i] @ cache.causal_weights_y[i].T
            sigma_ad[:, i] += .25 * yc.mean(axis=1)
        ad_i = cache.dt * (sigma_ad**2).sum(axis=1)
        return {"leftpoint": (left_i,left_i,left_j,left_i), "ce_i_only": (smooth_i,left_i,left_j,smooth_i),
                "ce_adapted": (smooth_i,ad_i,(dw*sigma_ad).sum(axis=1),np.minimum(smooth_i,ad_i))}
    xi = lambda s: np.full_like(s, .04)
    k = np.array([.94, 1., 1.04]) if check else np.array([1.])
    test_rho = -.64
    energy = engine.evaluate_ce_i_only_paths(cache,dw,y,eta,test_rho,xi,k)
    i, a, j = (energy[key] for key in ("I_T","I_ad","J_T"))
    banks = {"ce_i_only": (i,a,j,i), "leftpoint": (a,a,j,a)}
    original = {"ce_i_only":energy}
    if not only_energy:
        ad = engine.evaluate_ce_adapted_paths(cache,dw,y,eta,test_rho,xi,k)
        ai, aj = ad["I_ad"], ad["J_T"]
        banks["ce_adapted"] = (i,ai,aj,np.minimum(i,ai))
        original["ce_adapted"] = ad
    if check:
        original["leftpoint"] = engine.evaluate_leftpoint_paths(dw,y,.1,T,eta,test_rho,xi,k)
        for method, raw in original.items():
            got = price(banks[method],test_rho,k,control=False)
            np.testing.assert_allclose(got,raw["C_paths"].mean(axis=0),rtol=0,atol=2e-13)
    return banks

def join(banks):
    return tuple(np.concatenate(col) for col in zip(*banks))

def price(bank, rho, k, scale=1., control=True):
    # A is the variance used in the exponential martingale. B is the exact
    # coefficient of rho squared in the archived conditional Black variance.
    i, a, j, b = bank
    z = rho*scale
    log_f = z*j - .5*z*z*a
    f = np.exp(log_f)
    vol = scale*np.sqrt(np.maximum(i-rho*rho*b, 1e-30))
    d1 = (log_f[:,None] - np.log(k)[None,:])/vol[:,None] + .5*vol[:,None]
    call = (f[:,None]*ndtr(d1) - k*ndtr(d1-vol[:,None])).mean(axis=0)
    if control:
        call -= .5*np.expm1(log_f).mean()
    return call

def fit(bank,k,target,weight,scale=1.):
    def objective(rho):
        err = (price(bank,rho,k,scale)-target)*weight
        return float(err@err/len(k))
    # Coarse scan prevents the single-bracket solver from hiding a competing minimum.
    scan = np.linspace(LIMIT,0,7)
    losses = np.array([objective(x) for x in scan])
    candidates = [(losses[0],LIMIT),(losses[-1],0.)]
    for ix in range(len(scan)):
        if losses[ix] <= losses[max(0,ix-1)] and losses[ix] <= losses[min(ix+1,len(scan)-1)]:
            opt = minimize_scalar(objective,bounds=(scan[max(0,ix-1)],scan[min(ix+1,len(scan)-1)]),
                                  method="bounded",options={"xatol":2e-5})
            if not opt.success:
                raise RuntimeError(opt.message)
            candidates.append((opt.fun,opt.x))
    loss,rho = min(candidates)
    return float(rho),float(loss),losses

def interval(values):
    vals=np.asarray(values)
    return float(student_t.ppf(.975,len(vals)-1)*vals.std(ddof=1)/np.sqrt(len(vals)))
