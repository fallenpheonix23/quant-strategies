"""Win/loss trade study.

Collects round-trip trades from the static pairs strategy across many pairs,
samples 500 winners and 500 losers, and identifies what separates them via
group comparison + a standardised logistic regression. Saves the sample.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src import data, trades

FEATURES = ["entry_z", "adverse_z", "max_z", "min_z", "hold_days",
            "half_life", "pvalue", "corr", "entry_vol_pctile"]
N_PAIRS = 150
SEED = config.SEED


def main():
    prices = data.clean_prices(data.download_prices([]))
    pairs = pd.read_csv(os.path.join(config.OUTPUT_DIR, "cointegrated_pairs.csv"))

    df = trades.collect_trades(prices, pairs, N_PAIRS)
    # non-mean-reverting OU fits give inf half-life; flag and cap for analysis
    df["hl_inf"] = ~np.isfinite(df["half_life"])
    df["half_life"] = df["half_life"].replace([np.inf, -np.inf], 252).clip(upper=252)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
    print(f"[trades] collected {len(df)} trades across {df['pair'].nunique()} "
          f"pairs  |  overall win rate {df['win'].mean():.1%}")
    print(f"[trades] trades from non-mean-reverting (inf half-life) pairs: "
          f"{df['hl_inf'].mean():.1%}, win rate {df[df['hl_inf']]['win'].mean():.1%} "
          f"vs {df[~df['hl_inf']]['win'].mean():.1%} for finite half-life")

    wins = df[df["win"] == 1]
    losses = df[df["win"] == 0]
    print(f"[trades] {len(wins)} winners, {len(losses)} losers available")

    rng = np.random.RandomState(SEED)
    nw = min(500, len(wins))
    nl = min(500, len(losses))
    sw = wins.sample(nw, random_state=rng)
    sl = losses.sample(nl, random_state=rng)
    sample = pd.concat([sw, sl]).reset_index(drop=True)
    sample.to_csv(os.path.join(config.OUTPUT_DIR, "trade_sample.csv"), index=False)
    print(f"[trades] sampled {nw} winners + {nl} losers\n")

    # ---- group comparison -------------------------------------------------
    comp = pd.DataFrame({
        "winners_mean": sw[FEATURES].mean(),
        "losers_mean": sl[FEATURES].mean(),
    })
    comp["diff"] = comp["winners_mean"] - comp["losers_mean"]
    comp["pct_diff"] = comp["diff"] / sl[FEATURES].mean().abs()
    print("=" * 78)
    print("FEATURE MEANS — winners vs losers")
    print("=" * 78)
    print(comp.round(3).to_string())

    # average return and hold by exit reason
    print("\nBy exit reason (full collected set):")
    er = df.groupby("exit_reason").agg(
        n=("win", "size"), win_rate=("win", "mean"),
        avg_ret=("ret", "mean"), avg_hold=("hold_days", "mean")).round(3)
    print(er.to_string())

    # direction split
    print("\nBy direction:")
    dr = df.groupby("direction").agg(
        n=("win", "size"), win_rate=("win", "mean"),
        avg_ret=("ret", "mean")).round(3)
    print(dr.to_string())

    # ---- standardised logistic regression --------------------------------
    X = sample[FEATURES].copy()
    Xz = (X - X.mean()) / X.std()
    Xz = sm.add_constant(Xz)
    y = sample["win"]
    logit = sm.Logit(y, Xz).fit(disp=False)
    coef = pd.DataFrame({
        "coef": logit.params, "pvalue": logit.pvalues,
        "odds_ratio": np.exp(logit.params)}).drop("const")
    coef = coef.reindex(coef["coef"].abs().sort_values(ascending=False).index)
    print("\n" + "=" * 78)
    print("LOGISTIC REGRESSION — P(win), standardised features")
    print("(coef>0 => higher feature value favours winning)")
    print("=" * 78)
    print(coef.round(3).to_string())
    print(f"\npseudo-R^2 = {logit.prsquared:.3f}")

    # ---- bucketed win rates for the key drivers ---------------------------
    print("\n" + "=" * 78)
    print("WIN RATE BY FEATURE QUARTILE (full set)")
    print("=" * 78)
    for f in ["half_life", "hold_days", "adverse_z", "pvalue", "entry_vol_pctile"]:
        q = pd.qcut(df[f], 4, duplicates="drop")
        wr = df.groupby(q, observed=True)["win"].agg(["mean", "size"]).round(3)
        print(f"\n{f}:")
        print(wr.to_string())


if __name__ == "__main__":
    main()
