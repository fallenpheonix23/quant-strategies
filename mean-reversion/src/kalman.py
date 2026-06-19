"""Dynamic hedge ratio via a Kalman filter (Chan-style innovation signal).

We model  A_t = alpha_t + beta_t * B_t + noise, letting [beta_t, alpha_t] drift
as a random walk. Rather than apply a rolling z-score to the residual (which is
near-white-noise and barely tradeable), we trade on the filter's *innovation*:
the one-step forecast error e_t standardised by its own forecast standard
deviation sqrt(Q_t). This is the natural, look-ahead-free signal the filter
already produces.

The manual recursion below exposes e_t and Q_t, which pykalman's batch
``filter`` does not return; results match pykalman's state estimates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def kalman_hedge(a: pd.Series, b: pd.Series,
                 delta: float = 1e-5, obs_cov: float | None = None
                 ) -> dict:
    """Run the Kalman filter for a time-varying hedge ratio.

    Parameters
    ----------
    delta : how fast the state may drift; trans_cov = delta/(1-delta) * I.
        Larger -> more responsive hedge ratio, noisier signal.
    obs_cov : observation (measurement) noise variance. **Must match the price
        scale.** For raw dollar prices in the hundreds, a value of ~1 makes the
        filter overfit every tick and collapse the residual to noise. When None
        (default) we set it to the variance of the static OLS residual, which
        keeps the hedge ratio adapting on a sensible, tradeable timescale.

    Returns a dict of Series (all indexed like the inputs):
        alpha, beta : filtered state (intercept, hedge ratio)
        spread      : forecast error e_t  (A_t - predicted A_t)
        zscore      : standardised innovation  e_t / sqrt(Q_t)
    """
    a = a.astype(float)
    b = b.astype(float)
    idx = a.index
    n = len(a)

    if obs_cov is None:
        # variance of the full-sample OLS residual sets the observation scale
        x = np.vstack([b.values, np.ones(n)]).T
        coef, *_ = np.linalg.lstsq(x, a.values, rcond=None)
        obs_cov = float(np.var(a.values - x @ coef))
        obs_cov = max(obs_cov, 1e-6)

    trans_cov = delta / (1 - delta) * np.eye(2)
    x = np.zeros(2)               # state [beta, alpha]
    P = np.ones((2, 2))           # initial state covariance (diffuse-ish)

    betas = np.empty(n)
    alphas = np.empty(n)
    errs = np.empty(n)
    zs = np.empty(n)

    av = a.values
    bv = b.values
    for t in range(n):
        # predict (random walk: F = I)
        P = P + trans_cov
        H = np.array([bv[t], 1.0])          # observation maps state -> A_t
        y_pred = H @ x
        e = av[t] - y_pred                  # innovation / forecast error
        Q = H @ P @ H.T + obs_cov           # innovation variance
        K = (P @ H) / Q                     # Kalman gain
        x = x + K * e                       # update state
        P = P - np.outer(K, H @ P)

        betas[t] = x[0]
        alphas[t] = x[1]
        errs[t] = e
        zs[t] = e / np.sqrt(Q)

    return {
        "alpha": pd.Series(alphas, index=idx, name="alpha"),
        "beta": pd.Series(betas, index=idx, name="beta"),
        "spread": pd.Series(errs, index=idx, name="spread"),
        "zscore": pd.Series(zs, index=idx, name="zscore"),
    }
