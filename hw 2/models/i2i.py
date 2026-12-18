"""Построение item-to-item списков на факторах ALS."""

from __future__ import annotations

import numpy as np
from implicit.als import AlternatingLeastSquares


def fit_als(
    user_item_positive,
    factors: int = 64,
    iterations: int = 15,
    regularization: float = 0.1,
    random_state: int = 42,
    num_threads: int = 4,
):
    """Обучает ALS на CSR-матрице положительных взаимодействий user × item."""
    model = AlternatingLeastSquares(
        factors=factors,
        iterations=iterations,
        regularization=regularization,
        random_state=random_state,
        num_threads=num_threads,
    )
    model.fit(user_item_positive.tocsr())
    return model


def build_i2i_lists(item_factors, top_k: int = 100, batch_size: int = 500):
    """
    Строит top-K соседей для объектов с ненулевыми ALS-векторами.

    Возвращает:
      i2i_lists: {source_idx: [(candidate_idx, cosine_similarity), ...]}
      active_items: индексы объектов, для которых построены списки.

    Для экономии памяти сходство считается пакетами, а не одной
    полной матрицей для всего каталога.
    """
    item_factors = np.asarray(item_factors, dtype=np.float32)
    norms = np.linalg.norm(item_factors, axis=1)
    active_items = np.flatnonzero(norms > 1e-10)

    normalized = item_factors / np.maximum(norms[:, None], 1e-10)
    active_factors = normalized[active_items]

    k = min(top_k, max(len(active_items) - 1, 0))
    i2i_lists = {}

    if k == 0:
        return i2i_lists, active_items

    for start in range(0, len(active_items), batch_size):
        stop = min(start + batch_size, len(active_items))
        scores = active_factors[start:stop] @ active_factors.T

        for local_row, row in enumerate(scores):
            source_position = start + local_row
            row[source_position] = -np.inf

            candidate_positions = np.argpartition(row, -k)[-k:]
            candidate_positions = candidate_positions[
                np.argsort(row[candidate_positions])[::-1]
            ]

            source_idx = int(active_items[source_position])
            i2i_lists[source_idx] = [
                (int(active_items[pos]), float(row[pos]))
                for pos in candidate_positions
            ]

    return i2i_lists, active_items
