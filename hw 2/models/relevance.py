"""Обучение и оценка модели релевантности пар."""

from __future__ import annotations

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)

DEFAULT_FEATURES = [
    "als_score",
    "source_title_len",
    "candidate_title_len",
    "title_len_diff",
    "title_len_ratio",
]


def split_by_source(pairs, test_size=0.2, random_state=42):
    """Разбивает пары по source_idx, чтобы один источник не попал в обе части."""
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_idx, valid_idx = next(
        splitter.split(
            pairs,
            pairs["relevance_label"],
            groups=pairs["source_idx"],
        )
    )
    return pairs.iloc[train_idx].copy(), pairs.iloc[valid_idx].copy()


def train_relevance_model(
    train_pairs,
    valid_pairs,
    features=DEFAULT_FEATURES,
    random_state=42,
):
    """Обучает LightGBM-классификатор по автоматическим relevance_label."""
    model = LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=31,
        max_bin=63,
        random_state=random_state,
        n_jobs=4,
        verbosity=-1,
    )
    model.fit(
        train_pairs[features],
        train_pairs["relevance_label"],
    )

    probabilities = model.predict_proba(valid_pairs[features])[:, 1]
    metrics = {
        "roc_auc": roc_auc_score(
            valid_pairs["relevance_label"], probabilities
        ),
        "pr_auc": average_precision_score(
            valid_pairs["relevance_label"], probabilities
        ),
        "classification_report": classification_report(
            valid_pairs["relevance_label"],
            (probabilities >= 0.5).astype(int),
            zero_division=0,
        ),
    }
    return model, metrics
