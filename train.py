import os
import joblib
from src.evaluate import evaluate_all_models

ARTIFACT_PATH = os.path.join("artifacts", "model_cards_bundle.joblib")


def build_and_save_artifacts(save_path: str = ARTIFACT_PATH):
    print("Loading real UCI Breast Cancer Wisconsin dataset and evaluating classifiers...")
    bundle = evaluate_all_models()

    print(f"\nDataset: {bundle['dataset']['name']} ({bundle['dataset']['total_samples']} samples, {bundle['dataset']['num_features']} features)")
    print("=== Model Card Validation Summary (Threshold = 0.50) ===")
    for key, card in bundle["models"].items():
        m = card["metrics_at_05"]
        cv = card["operational_stats"]
        print(
            f"{card['short_name']:<22} | Acc: {m['accuracy']:.4f} | Prec: {m['precision']:.4f} | "
            f"Rec: {m['recall']:.4f} | F1: {m['f1']:.4f} | ROC-AUC: {m['roc_auc']:.4f} | "
            f"5-Fold CV AUC: {cv['cv_roc_auc_mean']:.4f} ± {cv['cv_roc_auc_std']:.4f}"
        )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(bundle, save_path)
    print(f"\nModel Card evaluation artifacts saved to {save_path}")
    return bundle


if __name__ == "__main__":
    build_and_save_artifacts()
