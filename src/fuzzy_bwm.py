import numpy as np
from scipy.optimize import minimize


# Pythagorean fuzzy Best-to-Others and Others-to-Worst judgments.
# These are the values supplied in the original script; replace them with
# documented expert judgments for a formal study.
BO = [
    (0.5, 0.4), (0.9, 0.1), (0.7, 0.2), (0.6, 0.3),
    (0.8, 0.1), (0.85, 0.15), (0.4, 0.5)
]
OW = [
    (0.7, 0.2), (0.4, 0.5), (0.5, 0.4), (0.6, 0.3),
    (0.45, 0.5), (0.35, 0.6), (0.9, 0.1)
]


def pythagorean_score(pair):
    membership, non_membership = pair
    if membership < 0 or non_membership < 0:
        raise ValueError("Fuzzy membership values must be non-negative.")
    if membership**2 + non_membership**2 > 1 + 1e-9:
        raise ValueError(
            f"Invalid Pythagorean fuzzy number {pair}: "
            "membership^2 + non_membership^2 must not exceed 1."
        )
    return membership**2 - non_membership**2


def calculate_pf_bwm_weights(n_criteria, best_index, worst_index, bo=BO, ow=OW):
    if len(bo) != n_criteria or len(ow) != n_criteria:
        raise ValueError("BO and OW must contain one judgment per criterion.")
    if not (0 <= best_index < n_criteria and 0 <= worst_index < n_criteria):
        raise ValueError("Best and worst criterion indices are out of range.")

    bo_scores = np.asarray([pythagorean_score(x) for x in bo], dtype=float)
    ow_scores = np.asarray([pythagorean_score(x) for x in ow], dtype=float)

    def objective(weights):
        errors = []
        for i in range(n_criteria):
            # Small epsilon avoids division by zero during optimization.
            errors.append(abs(weights[best_index] / max(weights[i], 1e-12) - bo_scores[i]))
            errors.append(abs(weights[i] / max(weights[worst_index], 1e-12) - ow_scores[i]))
        return max(errors)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(1e-5, 1.0)] * n_criteria
    initial = np.full(n_criteria, 1.0 / n_criteria)

    result = minimize(
        objective, initial, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-10}
    )
    if not result.success:
        raise RuntimeError(f"PF-BWM optimization failed: {result.message}")

    weights = np.clip(result.x, 0, None)
    weights /= weights.sum()
    return weights, float(result.fun)
