import os
from pathlib import Path
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from .data_loader import load_dataset
from .models import build_transfer_model, preprocess_for_model
from .evaluation import evaluate_model, CRITERIA_NAMES
from .fuzzy_bwm import calculate_pf_bwm_weights
from .vikor import normalize_decision_matrix, calculate_vikor


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_DIR = os.getenv("TRAIN_DIR", str(ROOT / "data" / "chest_xray" / "train"))
VAL_DIR = os.getenv("VAL_DIR", str(ROOT / "data" / "chest_xray" / "val"))
TEST_DIR = os.getenv("TEST_DIR", str(ROOT / "data" / "chest_xray" / "test"))

IMG_SIZE = int(os.getenv("IMG_SIZE", "256"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
EPOCHS = int(os.getenv("EPOCHS", "15"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.0001"))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
VIKOR_V = float(os.getenv("VIKOR_V", "0.5"))
MODEL_NAMES = ["VGG16", "ResNet50", "DenseNet121", "MobileNetV2"]

# Criterion indices: Sensitivity is best; inference time is worst.
BEST_CRITERION_INDEX = 1
WORST_CRITERION_INDEX = 6


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def main():
    set_seed(RANDOM_SEED)
    print("TensorFlow:", tf.__version__)
    print("Loading dataset...")
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_dataset(
        TRAIN_DIR, VAL_DIR, TEST_DIR, image_size=IMG_SIZE
    )

    decision_rows = []

    for model_name in MODEL_NAMES:
        print(f"\n{'=' * 70}\nTraining {model_name}\n{'=' * 70}")
        model = build_transfer_model(
            model_name, image_size=IMG_SIZE, learning_rate=LEARNING_RATE
        )

        train_input = preprocess_for_model(x_train, model_name)
        val_input = preprocess_for_model(x_val, model_name)
        test_input = preprocess_for_model(x_test, model_name)

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7
            ),
        ]

        history = model.fit(
            train_input, y_train,
            validation_data=(val_input, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
        )

        pd.DataFrame(history.history).to_csv(
            OUTPUT_DIR / f"training_history_{model_name}.csv", index=False
        )

        metrics = evaluate_model(model, test_input, y_test)
        decision_rows.append(metrics)

        # Save trained weights/model for reproducibility and later analysis.
        model.save(OUTPUT_DIR / f"{model_name.lower()}_model.keras")
        del model, train_input, val_input, test_input
        tf.keras.backend.clear_session()

    decision_df = pd.DataFrame(
        decision_rows, index=MODEL_NAMES, columns=CRITERIA_NAMES
    )
    decision_df.index.name = "Model"
    decision_df.to_csv(OUTPUT_DIR / "decision_matrix.csv")
    print("\nDecision matrix:\n", decision_df)

    normalized_df = normalize_decision_matrix(
        decision_df, cost_criteria={"Time(ms)"}
    )
    normalized_df.to_csv(OUTPUT_DIR / "normalized_decision_matrix.csv", index_label="Model")

    weights, optimization_error = calculate_pf_bwm_weights(
        n_criteria=len(CRITERIA_NAMES),
        best_index=BEST_CRITERION_INDEX,
        worst_index=WORST_CRITERION_INDEX,
    )
    weights_df = pd.DataFrame({
        "Criterion": CRITERIA_NAMES,
        "Weight": weights,
    })
    weights_df.to_csv(OUTPUT_DIR / "pf_bwm_weights.csv", index=False)

    ranking_df = calculate_vikor(normalized_df, weights, v=VIKOR_V)
    ranking_df.to_csv(OUTPUT_DIR / "vikor_ranking.csv", index=False)

    print("\nPF-BWM weights:")
    print(weights_df.to_string(index=False))
    print(f"PF-BWM optimization objective: {optimization_error:.8f}")
    print("\nVIKOR ranking:")
    print(ranking_df.to_string(index=False))
    print(f"\nBest-ranked model: {ranking_df.iloc[0]['Model']}")
    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
