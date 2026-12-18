"""Обучение модели аттрактивности и ранжирование кандидатов."""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

DEFAULT_FEATURES = [
    "als_score",
    "tfidf_similarity",
    "user_als_score",
]


def add_user_als_score(
    frame,
    user2idx,
    als_model,
    user_column="user_id",
    candidate_column="candidate_idx",
):
    """Добавляет скалярное произведение факторов пользователя и кандидата."""
    result = frame.copy()
    user_indices = result[user_column].map(user2idx)

    if user_indices.isna().any():
        raise ValueError("В таблице есть пользователи без ALS-индекса.")

    candidate_indices = result[candidate_column].to_numpy(dtype=int)
    user_indices = user_indices.to_numpy(dtype=int)

    result["user_als_score"] = np.sum(
        als_model.user_factors[user_indices]
        * als_model.item_factors[candidate_indices],
        axis=1,
    )
    return result


def train_attractiveness_model(
    train_pairs,
    valid_pairs,
    features=DEFAULT_FEATURES,
    label_column="rating",
    random_state=42,
):
    """Обучает LightGBM на положительных и отрицательных оценках 1/0."""
    model = LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=15,
        max_bin=63,
        random_state=random_state,
        n_jobs=4,
        verbosity=-1,
    )
    model.fit(train_pairs[features], train_pairs[label_column])

    probabilities = model.predict_proba(valid_pairs[features])[:, 1]
    metrics = {
        "roc_auc": roc_auc_score(valid_pairs[label_column], probabilities),
        "pr_auc": average_precision_score(
            valid_pairs[label_column], probabilities
        ),
    }
    return model, metrics


def rank_candidates(model, candidates, features=DEFAULT_FEATURES):
    """Добавляет attract_score и сортирует кандидатов по нему."""
    result = candidates.copy()
    result["attract_score"] = model.predict_proba(result[features])[:, 1]
    return result.sort_values(
        ["user_id", "attract_score"],
        ascending=[True, False],
    )
