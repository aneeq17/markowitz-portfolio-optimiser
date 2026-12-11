"""
Markowitz and Single-Index Model portfolio optimiser.

Rebuilds, as a reusable tool, the Excel model I made in an investments course
(UNSW, 2025): ten large US stocks, monthly returns, efficient frontier.

For any set of tickers it computes:
  - the global minimum-variance portfolio (GMVP), with and without short sales
  - the maximum-Sharpe (tangency) portfolio, with and without short sales
  - the utility-maximising portfolio for a given risk aversion A
    (U = E[r] - 0.5 * A * var)
  - all of the above again using the Single-Index Model (SIM) covariance
    matrix, which replaces the full sample covariance with
    beta_i * beta_j * var(market) + residual variance on the diagonal

Usage:
  python portfolio_optimiser.py                       # default ten stocks, 2014-2018
  python portfolio_optimiser.py AAPL MSFT JPM --start 2019-01-01 --end 2024-12-31
"""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize

DEFAULT = ["ADBE", "MCD", "BLK", "GOOGL", "AMZN", "MA", "IBM", "JPM", "WMT", "CVX"]


# ------------------------------------------------------------------ data
def monthly_returns(tickers, start, end, market="^GSPC") -> pd.DataFrame:
    import yfinance as yf

    px = yf.download(list(tickers) + [market], start=start, end=end,
                     interval="1mo", auto_adjust=True, progress=False)["Close"]
    rets = px.pct_change().dropna(how="all").dropna(axis=1, how="all").dropna()
    return rets.rename(columns={market: "MKT"})


# ------------------------------------------------------------ estimates
def sample_moments(rets: pd.DataFrame, periods=12):
    assets = rets.drop(columns="MKT", errors="ignore")
    return assets.mean() * periods, assets.cov() * periods


def sim_moments(rets: pd.DataFrame, periods=12):
    """Single-Index Model covariance: Cov(i, j) = b_i b_j var(M); var(i) adds residual variance."""
    m = rets["MKT"]
    assets = rets.drop(columns="MKT")
    var_m = m.var()
    betas = assets.apply(lambda s: np.cov(s, m)[0, 1] / var_m)
    resid_var = assets.var() - betas ** 2 * var_m
    cov = np.outer(betas, betas) * var_m + np.diag(resid_var)
    cov = pd.DataFrame(cov, index=assets.columns, columns=assets.columns) * periods
    return assets.mean() * periods, cov, betas


# ----------------------------------------------------------- optimisers
def _solve(objective, n, long_only):
    bounds = [(0, 1)] * n if long_only else [(-2, 2)] * n
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    res = minimize(objective, np.full(n, 1 / n), bounds=bounds, constraints=cons, method="SLSQP",
                   options={"ftol": 1e-12, "maxiter": 1000})
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def gmvp(cov, long_only=False):
    C = cov.values
    if not long_only:  # closed form
        ones = np.ones(len(C))
        w = np.linalg.solve(C, ones)
        return w / w.sum()
    return _solve(lambda w: w @ C @ w, len(C), True)


def max_sharpe(mu, cov, rf, long_only=False):
    C, ex = cov.values, mu.values - rf
    if not long_only:  # closed form tangency portfolio
        w = np.linalg.solve(C, ex)
        return w / w.sum()
    return _solve(lambda w: -(w @ ex) / np.sqrt(w @ C @ w), len(C), True)


def max_utility(mu, cov, A, long_only=False):
    C, m = cov.values, mu.values
    return _solve(lambda w: -(w @ m - 0.5 * A * w @ C @ w), len(C), long_only)


def stats(w, mu, cov, rf):
    r, s = float(w @ mu.values), float(np.sqrt(w @ cov.values @ w))
    return {"Return": r, "Std dev": s, "Sharpe": (r - rf) / s}


def report(rets, rf=0.03, A=4.0):
    out = {}
    for label, (mu, cov) in {
        "Markowitz": sample_moments(rets),
        "SIM": sim_moments(rets)[:2],
    }.items():
        for name, w in {
            "GMVP (shorts allowed)": gmvp(cov),
            "GMVP (long only)": gmvp(cov, True),
            "Max Sharpe (shorts allowed)": max_sharpe(mu, cov, rf),
            "Max Sharpe (long only)": max_sharpe(mu, cov, rf, True),
            f"Max utility, A={A:g} (shorts allowed)": max_utility(mu, cov, A),
        }.items():
            out[(label, name)] = {**stats(w, mu, cov, rf), **dict(zip(cov.index, np.round(w, 3)))}
    return pd.DataFrame(out).T


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tickers", nargs="*", default=DEFAULT)
    p.add_argument("--start", default="2013-12-01")
    p.add_argument("--end", default="2019-01-01")
    p.add_argument("--rf", type=float, default=0.03)
    p.add_argument("--risk-aversion", type=float, default=4.0)
    a = p.parse_args()
    pd.set_option("display.width", 200)
    print(report(monthly_returns(a.tickers, a.start, a.end), a.rf, a.risk_aversion).round(3))
