"""Bounded least-squares calibration of (sigma0, nu, rho) and the frozen SPXW panel of Round 04."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROUND = Path(__file__).resolve().parent / "round04"
LOWER = np.array([0.02, 0.0, -0.99])
UPPER = np.array([1.00, 3.0, 0.0])
NAMES = ("sigma0", "nu", "rho")


def load_panel():
    """Frozen Round 04 inputs: 127 HistoricalData sessions and the separate Cboe session, unchanged."""
    sess = pd.read_csv(ROUND / "calibration" / "outputs" / "sessions.csv").query("status == 'ok'")
    quotes = pd.read_csv(ROUND / "market_inputs" / "prepared" / "selected_quotes.csv")
    panel = []
    for row in sess.sort_values(["source", "date"]).itertuples():
        g = quotes[(quotes.source == row.source) & (quotes.date == row.date)]
        tr, te = g[g.train].sort_values("K"), g[~g.train].sort_values("K")
        panel.append(dict(
            source=row.source, date=row.date, T=float(row.T), F=float(row.F), D=float(row.D), vol=float(row.vol),
            k=tr.K.to_numpy(), target=tr.target.to_numpy(), weight=tr.weight.to_numpy(),
            kt=te.K.to_numpy(), target_t=te.target.to_numpy(), weight_t=te.weight.to_numpy(),
            offset_t=te.offset.to_numpy(), mid_t=te.mid.to_numpy(), bid_t=te.bid.to_numpy(), ask_t=te.ask.to_numpy(),
        ))
    return panel


def fit(price_fn, k, target, weight, starts, ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=400):
    """Minimise mean squared half-spread-scaled premium residuals over the box; best of several starts."""
    def residual(x):
        return (price_fn(x, k) - target) * weight

    best, tried = None, []
    for x0 in starts:
        x0 = np.clip(np.asarray(x0, dtype=float), LOWER + 1e-9, UPPER - 1e-9)
        opt = least_squares(residual, x0, bounds=(LOWER, UPPER), method="trf", x_scale=np.array([0.05, 0.2, 0.2]),
                            ftol=ftol, xtol=xtol, gtol=gtol, max_nfev=max_nfev)
        loss = float(np.mean(opt.fun ** 2))
        tried.append((loss, opt.x.copy(), opt.status, opt.nfev))
        if best is None or loss < best[0]:
            best = (loss, opt)
    loss, opt = best
    return dict(x=opt.x.copy(), loss=loss, jac=opt.jac.copy(), fun=opt.fun.copy(), status=int(opt.status),
                nfev=int(sum(t[3] for t in tried)), starts=tried)


def identification_se(jac, fun):
    """Gauss-Newton standard errors of (sigma0, nu, rho).

    spread: quote errors uniform within the spread, variance 1/3 in half-spread units (market resolution).
    residual: residual variance sum(r^2)/(m - 3) (includes model misfit)."""
    jtj = jac.T @ jac
    try:
        cov = np.linalg.inv(jtj)
    except np.linalg.LinAlgError:
        return np.full(3, np.nan), np.full(3, np.nan)
    se_spread = np.sqrt(np.maximum(np.diag(cov) / 3.0, 0.0))
    dof = max(len(fun) - 3, 1)
    se_resid = np.sqrt(np.maximum(np.diag(cov) * float(fun @ fun) / dof, 0.0))
    return se_spread, se_resid


def active_bounds(x, tol=1e-6):
    return [NAMES[i] for i in range(3) if x[i] - LOWER[i] < tol or UPPER[i] - x[i] < tol]
