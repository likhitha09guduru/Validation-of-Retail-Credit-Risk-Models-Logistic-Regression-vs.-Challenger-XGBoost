"""
Shared helper functions for the credit scorecard project.

Every notebook imports from here, so WOE, IV, VIF, PSI and the metrics are
calculated the same way in every step.

Conventions
-----------
- Target: Default_y (1 = bad / defaulted, 0 = good).
- WOE = ln(share of goods in bin / share of bads in bin).
  Positive WOE = safer than average, negative WOE = riskier than average.
- Bin counts are smoothed by adding 0.5 to goods and bads, so a bin with
  no bads (or no goods) still gets a finite WOE instead of being dropped.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score, roc_curve

SMOOTH = 0.5


# ----------------------------------------------------------------------------
# WOE / IV
# ----------------------------------------------------------------------------
def _is_categorical(s):
    return not pd.api.types.is_numeric_dtype(s)


def numeric_edges(x, n_bins=5):
    """Quantile bin edges from the data in x, with open ends (-inf, +inf)."""
    x = pd.Series(x).dropna().astype(float)
    qs = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    inner = qs[1:-1]
    return np.concatenate([[-np.inf], inner, [np.inf]])


def assign_bins(x, edges=None, categories=None):
    """Map values to bin labels (numeric: interval index; categorical: the category)."""
    x = pd.Series(x)
    if categories is not None:
        return x.astype(str).where(x.astype(str).isin(categories), "OTHER")
    return pd.cut(x.astype(float), bins=edges, right=True, include_lowest=True)


def woe_table(x, y, n_bins=5, categorical=None):
    """
    WOE / IV table for one variable.
    Returns (table, edges, categories). Bins are learnt from x, so call this
    on TRAINING data only and apply the result to other data with assign_bins.
    """
    x = pd.Series(x).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    if categorical is None:
        categorical = _is_categorical(x)

    if categorical:
        categories = sorted(x.astype(str).unique())
        edges = None
        bins = assign_bins(x, categories=categories)
    else:
        categories = None
        edges = numeric_edges(x, n_bins)
        bins = assign_bins(x, edges=edges)

    t = (pd.DataFrame({"bin": bins, "y": y})
           .groupby("bin", observed=True)["y"].agg(count="count", bad="sum"))
    t["good"] = t["count"] - t["bad"]
    good_s, bad_s = t["good"] + SMOOTH, t["bad"] + SMOOTH
    t["dist_good"] = good_s / good_s.sum()
    t["dist_bad"] = bad_s / bad_s.sum()
    t["bad_rate"] = t["bad"] / t["count"]
    t["woe"] = np.log(t["dist_good"] / t["dist_bad"])
    t["iv_part"] = (t["dist_good"] - t["dist_bad"]) * t["woe"]
    t = t.reset_index()
    t["bin"] = t["bin"].astype(str)
    return t, edges, categories


def iv_strength(iv):
    if iv < 0.02:
        return "Not useful"
    if iv < 0.1:
        return "Weak"
    if iv < 0.3:
        return "Medium"
    if iv < 0.5:
        return "Strong"
    return "Very strong - check for leakage"


def iv_summary(df, features, target, n_bins=5):
    """IV for every feature, sorted from strongest to weakest."""
    rows = []
    for f in features:
        t, _, _ = woe_table(df[f], df[target], n_bins=n_bins)
        iv = t["iv_part"].sum()
        rows.append({"Variable": f, "IV": round(iv, 4), "Strength": iv_strength(iv),
                     "Type": "categorical" if _is_categorical(df[f]) else "numeric"})
    return pd.DataFrame(rows).sort_values("IV", ascending=False).reset_index(drop=True)


def woe_direction_changes(df, feature, target, n_bins=5):
    """Number of times WOE changes direction across ordered numeric bins (0 = monotonic)."""
    t, _, _ = woe_table(df[feature], df[target], n_bins=n_bins, categorical=False)
    if len(t) < 3:
        return 0
    signs = np.sign(np.diff(t["woe"].values))
    signs = signs[signs != 0]
    return int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0


class WOEBinner(BaseEstimator, TransformerMixin):
    """
    Learns WOE bins on the data it is fitted on and replaces each value with its
    bin's WOE. Works inside sklearn Pipelines / cross-validation, so bins are
    always learnt on the training fold only.
    """

    def __init__(self, features=None, n_bins=5):
        self.features = features
        self.n_bins = n_bins

    def fit(self, X, y):
        X = pd.DataFrame(X)
        y = pd.Series(np.asarray(y))
        self.features_ = list(self.features) if self.features is not None else list(X.columns)
        self.tables_, self.edges_, self.categories_ = {}, {}, {}
        for f in self.features_:
            t, e, c = woe_table(X[f].reset_index(drop=True), y, n_bins=self.n_bins)
            self.tables_[f], self.edges_[f], self.categories_[f] = t, e, c
        self.iv_ = pd.Series({f: self.tables_[f]["iv_part"].sum() for f in self.features_})
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = pd.DataFrame(index=X.index)
        for f in self.features_:
            bins = assign_bins(X[f], self.edges_[f], self.categories_[f]).astype(str)
            woe_map = dict(zip(self.tables_[f]["bin"], self.tables_[f]["woe"]))
            out[f] = bins.map(woe_map).fillna(0.0).astype(float)  # unseen bin -> neutral WOE
        return out

    def bin_labels(self, X):
        """Bin label of every value (used for CSI)."""
        X = pd.DataFrame(X)
        return pd.DataFrame({f: assign_bins(X[f], self.edges_[f], self.categories_[f]).astype(str)
                             for f in self.features_}, index=X.index)


# ----------------------------------------------------------------------------
# Multicollinearity
# ----------------------------------------------------------------------------
def vif_table(X):
    """Variance Inflation Factor for each column: VIF = 1 / (1 - R^2 of that column on all others)."""
    X = pd.DataFrame(X).astype(float)
    rows = []
    for col in X.columns:
        yv = X[col].values
        others = X.drop(columns=col).values
        A = np.column_stack([np.ones(len(X)), others])
        coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
        resid = yv - A @ coef
        ss_tot = ((yv - yv.mean()) ** 2).sum()
        r2 = 1 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else 0.0
        rows.append({"Variable": col, "VIF": np.inf if r2 >= 1 else 1 / (1 - r2)})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Stability
# ----------------------------------------------------------------------------
def psi(expected, actual, buckets=10):
    """
    Population Stability Index of `actual` against `expected`.
    Buckets are deciles of `expected`. <0.10 stable, 0.10-0.25 moderate, >0.25 significant.
    """
    expected = pd.Series(expected).dropna().astype(float)
    actual = pd.Series(actual).dropna().astype(float)
    edges = numeric_edges(expected, buckets)
    e = pd.cut(expected, edges).value_counts(normalize=True, sort=False)
    a = pd.cut(actual, edges).value_counts(normalize=True, sort=False)
    e, a = e.clip(lower=1e-4), a.clip(lower=1e-4)
    return float(((a - e) * np.log(a / e)).sum())


def csi_from_labels(expected_labels, actual_labels):
    """Characteristic Stability Index from bin labels (same formula as PSI)."""
    e = pd.Series(expected_labels).value_counts(normalize=True)
    a = pd.Series(actual_labels).value_counts(normalize=True)
    idx = e.index.union(a.index)
    e = e.reindex(idx, fill_value=0).clip(lower=1e-4)
    a = a.reindex(idx, fill_value=0).clip(lower=1e-4)
    return float(((a - e) * np.log(a / e)).sum())


def stability_flag(v):
    return "Stable" if v < 0.10 else ("Moderate shift" if v <= 0.25 else "Significant shift")


# ----------------------------------------------------------------------------
# Performance
# ----------------------------------------------------------------------------
def auc_gini_ks(y_true, risk_score):
    """risk_score: higher = riskier (e.g. predicted probability of default)."""
    auc = roc_auc_score(y_true, risk_score)
    fpr, tpr, _ = roc_curve(y_true, risk_score)
    return auc, 2 * auc - 1, float(np.max(tpr - fpr))
