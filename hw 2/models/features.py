"""Расчёт признаков для пар source item — candidate item."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def fit_title_tfidf(active_items_df, max_features=2000, min_df=3, max_df=0.95):
    """Обучает TF-IDF по заголовкам объектов."""
    texts = active_items_df["title"].fillna("").astype(str).tolist()
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, normalize(matrix, norm="l2", axis=1)


def make_pair_features(i2i_lists, active_items, tfidf_matrix, active_items_df):
    """
    Создаёт таблицу пар с ALS- и TF-IDF-сходством и признаками длины заголовков.

    Индексы source/candidate в i2i_lists — глобальные индексы каталога.
    active_items задаёт соответствие глобальных индексов строкам TF-IDF.
    """
    rows = [
        (source_idx, candidate_idx, score)
        for source_idx, neighbors in i2i_lists.items()
        for candidate_idx, score in neighbors
    ]
    pairs = pd.DataFrame(
        rows, columns=["source_idx", "candidate_idx", "als_score"]
    )
    if pairs.empty:
        return pairs

    active_items = np.asarray(active_items)
    source_local = np.searchsorted(active_items, pairs["source_idx"].to_numpy())
    candidate_local = np.searchsorted(active_items, pairs["candidate_idx"].to_numpy())

    tfidf_scores = np.asarray(
        tfidf_matrix[source_local]
        .multiply(tfidf_matrix[candidate_local])
        .sum(axis=1)
    ).ravel()
    pairs["tfidf_similarity"] = tfidf_scores

    title_lengths = (
        active_items_df["title"].fillna("").astype(str).str.len().to_numpy()
    )
    source_len = title_lengths[source_local]
    candidate_len = title_lengths[candidate_local]

    pairs["source_title_len"] = source_len
    pairs["candidate_title_len"] = candidate_len
    pairs["title_len_diff"] = np.abs(source_len - candidate_len)
    pairs["title_len_ratio"] = (
        np.minimum(source_len, candidate_len)
        / np.maximum(source_len, candidate_len).clip(min=1)
    )
    return pairs


def apply_tfidf_relevance_filter(pairs, threshold=0.1):
    """Оставляет пары, у которых TF-IDF сходство не ниже порога."""
    result = pairs.copy()
    result["relevance_label"] = (
        result["tfidf_similarity"] >= threshold
    ).astype("int8")
    return result[result["relevance_label"] == 1].copy()
