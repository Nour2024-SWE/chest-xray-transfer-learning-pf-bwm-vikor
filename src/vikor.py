import numpy as np
import pandas as pd


def normalize_decision_matrix(decision_df, cost_criteria):
    """Normalize all criteria to benefit form; larger normalized values are better."""
    normalized = decision_df.astype(float).copy()

    for column in normalized.columns:
        values = normalized[column].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite values found in criterion: {column}")

        if column in cost_criteria:
            positive = values[values > 0]
            if len(positive) == 0:
                normalized[column] = 1.0
            else:
                best = positive.min()
                normalized[column] = np.where(values > 0, best / np.maximum(values, 1e-12), 0.0)
        else:
            maximum = values.max()
            normalized[column] = values / maximum if maximum > 0 else 0.0

    return normalized


def calculate_vikor(normalized_df, weights, v=0.5):
    if not 0 <= v <= 1:
        raise ValueError("VIKOR parameter v must be between 0 and 1.")
    matrix = normalized_df.to_numpy(dtype=float)
    weights = np.asarray(weights, dtype=float)

    if matrix.shape[1] != len(weights):
        raise ValueError("Number of weights must match the number of criteria.")

    best = matrix.max(axis=0)
    worst = matrix.min(axis=0)
    ranges = best - worst
    ranges[ranges == 0] = 1.0

    weighted_regret = weights * (best - matrix) / ranges
    s_values = weighted_regret.sum(axis=1)
    r_values = weighted_regret.max(axis=1)

    s_range = s_values.max() - s_values.min()
    r_range = r_values.max() - r_values.min()
    s_term = (s_values - s_values.min()) / s_range if s_range > 0 else np.zeros_like(s_values)
    r_term = (r_values - r_values.min()) / r_range if r_range > 0 else np.zeros_like(r_values)
    q_values = v * s_term + (1.0 - v) * r_term

    results = pd.DataFrame({
        "Model": normalized_df.index,
        "S": s_values,
        "R": r_values,
        "Q": q_values,
    }).sort_values("Q", ascending=True, kind="stable").reset_index(drop=True)

    results.insert(0, "Rank", np.arange(1, len(results) + 1))
    return results
