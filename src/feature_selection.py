"""Feature cleaning + selection (fit ONLY on training data).

All fitted operations (constant removal, correlation filter, MI/KBest/RFE)
learn parameters from the training fold exclusively.
"""
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, SelectKBest, f_classif

from .config import SEED


def clean_features(X: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Replace inf->NaN, fill NaN with train medians, drop constant/near-constant cols.

    Median imputation values are computed from the frame passed in (training data).
    Returns (cleaned_X, list_of_dropped_columns).
    """
    X = X.copy()
    dropped = []
    X = X.replace([np.inf, -np.inf], np.nan)
    nan_cols = X.columns[X.isna().all()].tolist()
    if nan_cols:
        dropped += nan_cols
        X = X.drop(columns=nan_cols)
    medians = X.median(numeric_only=True)
    X = X.fillna(medians)
    # constant / near-constant
    nunique = X.nunique()
    const_cols = nunique[nunique <= 1].index.tolist()
    dropped += const_cols
    X = X.drop(columns=const_cols)
    if verbose and dropped:
        print(f"  dropped {len(dropped)} constant/NaN-only features: {dropped[:10]}...")
    return X, dropped


def correlation_filter(X_train: pd.DataFrame, threshold: float = 0.95,
                       verbose: bool = True) -> list[str]:
    """Greedy correlation filter learned from training data only.

    Returns list of columns to KEEP.
    """
    corr = X_train.corr(numeric_only=True).abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if (upper[col] > threshold).any()]
    keep = [c for c in X_train.columns if c not in to_drop
            and c not in ("class", "split", "path", "image_id")]
    if verbose:
        print(f"  correlation filter (>{threshold}): drop {len(to_drop)}, keep {len(keep)}")
    return keep


def mutual_info_select(X_train: pd.DataFrame, y_train: np.ndarray, k: int = 60,
                       seed: int = SEED) -> list[str]:
    mi = mutual_info_classif(X_train.values, y_train, discrete_features=False,
                             random_state=seed)
    mi_s = pd.Series(mi, index=X_train.columns).sort_values(ascending=False)
    return mi_s.head(k).index.tolist()


def kbest_select(X_train: pd.DataFrame, y_train: np.ndarray, k: int = 60) -> list[str]:
    kb = SelectKBest(f_classif, k=min(k, X_train.shape[1]))
    kb.fit(X_train.values, y_train)
    return X_train.columns[kb.get_support()].tolist()


def rfe_select(X_train: pd.DataFrame, y_train: np.ndarray, k: int = 60) -> list[str]:
    """RFE with a linear SVM, on scaled data (expensive; use for k <= 100)."""
    from sklearn.svm import LinearSVC
    from sklearn.feature_selection import RFE
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_train.values)
    est = LinearSVC(class_weight="balanced", max_iter=5000, random_state=SEED)
    rfe = RFE(est, n_features_to_select=k, step=0.2)
    rfe.fit(Xs, y_train)
    return X_train.columns[rfe.get_support()].tolist()
