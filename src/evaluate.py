import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)


def load_real_clinical_dataset(test_size: float = 0.25, random_state: int = 42):
    """
    Loads the real-world UCI Breast Cancer Wisconsin (Diagnostic) dataset via scikit-learn.
    Note: In scikit-learn's encoding, 0 = malignant and 1 = benign.
    We remap positive class y = 1 to 'Malignant' so clinical sensitivity/recall directly
    measures malignant tumor detection.
    """
    raw = load_breast_cancer(as_frame=True)
    X = raw.data.copy()
    # Map 1 -> Malignant (positive class), 0 -> Benign (negative class)
    y = (raw.target == 0).astype(int).values
    feature_names = list(raw.feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    dataset_metadata = {
        "name": "Breast Cancer Wisconsin (Diagnostic)",
        "source": "UCI Machine Learning Repository / scikit-learn",
        "total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "num_features": int(X.shape[1]),
        "positive_class": "Malignant (1)",
        "negative_class": "Benign (0)",
        "class_balance": {
            "malignant_count": int(np.sum(y == 1)),
            "benign_count": int(np.sum(y == 0)),
            "malignant_pct": round(float(np.mean(y == 1) * 100), 1),
            "benign_pct": round(float(np.mean(y == 0) * 100), 1),
        },
        "feature_names": feature_names,
    }
    return X_train, X_test, y_train, y_test, dataset_metadata


def build_candidate_models():
    return {
        "logistic_regression": {
            "name": "Logistic Regression (L2 Regularized)",
            "short_name": "Logistic Regression",
            "family": "Linear Generalized Model",
            "version": "v1.2.0",
            "estimator": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=42)),
            "intended_use": "Interpretable first-line diagnostic triage screening where linear feature weights require clinical auditability.",
            "limitations": "Assumes linear log-odds boundaries; may underfit complex non-linear morphological interactions across cell nuclei.",
            "ethical_considerations": "False negatives carry high clinical risk; operating threshold should prioritize high recall over raw accuracy.",
            "hyperparameters": {"penalty": "L2", "C": 1.0, "scaler": "StandardScaler"},
        },
        "random_forest": {
            "name": "Random Forest Classifier",
            "short_name": "Random Forest",
            "family": "Bagged Decision Tree Ensemble",
            "version": "v1.2.0",
            "estimator": RandomForestClassifier(
                n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42
            ),
            "intended_use": "Non-linear tabular classification capturing threshold interactions between cell radius, concavity, and texture.",
            "limitations": "Lower individual prediction transparency compared to linear models; probability estimates can cluster away from 0 and 1.",
            "ethical_considerations": "Requires subgroup error auditing across tumor size quartiles before clinical decision support deployment.",
            "hyperparameters": {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 3},
        },
        "gradient_boosting": {
            "name": "Gradient Boosted Trees",
            "short_name": "Gradient Boosting",
            "family": "Sequential Boosting Ensemble",
            "version": "v1.2.0",
            "estimator": GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.06, max_depth=3, random_state=42
            ),
            "intended_use": "High-discrimination secondary diagnostic risk stratification on structured FNA cytology measurements.",
            "limitations": "Sensitive to small-sample noise if tree depth or learning rate is not regularized.",
            "ethical_considerations": "Must be paired with human pathologist review; not intended for autonomous diagnostic sign-off.",
            "hyperparameters": {"n_estimators": 150, "learning_rate": 0.06, "max_depth": 3},
        },
        "rbf_svm": {
            "name": "Support Vector Machine (RBF Kernel)",
            "short_name": "RBF SVM",
            "family": "Kernel Margin Classifier",
            "version": "v1.2.0",
            "estimator": make_pipeline(StandardScaler(), SVC(C=1.5, kernel="rbf", probability=True, random_state=42)),
            "intended_use": "Smooth non-linear boundary separation in standardized 30-dimensional morphological feature space.",
            "limitations": "Platt-scaled probabilities rely on internal cross-validation; lacks native tree-based feature importances.",
            "ethical_considerations": "Sensitive to feature scaling drift if upstream laboratory measurement equipment is recalibrated.",
            "hyperparameters": {"kernel": "rbf", "C": 1.5, "probability": True},
        },
    }


def extract_feature_importance(estimator, feature_names):
    model = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    if hasattr(model, "feature_importances_"):
        raw_imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        raw_imp = np.abs(model.coef_[0])
    else:
        return []

    total = np.sum(raw_imp) or 1.0
    norm_imp = raw_imp / total
    pairs = sorted(zip(feature_names, norm_imp), key=lambda x: x[1], reverse=True)[:8]
    return [{"feature": name, "importance": round(float(val), 4)} for name, val in pairs]


def compute_subgroup_slice_metrics(X_test: pd.DataFrame, y_test: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5):
    """
    Evaluates model fairness and consistency across tumor size slices (quartiles of 'mean radius')
    to surface hidden performance disparities in the Model Card.
    """
    radii = X_test["mean radius"].values
    q25, q50, q75 = np.percentile(radii, [25, 50, 75])
    slices = [
        ("Q1: Small Nuclei (< %.1f)" % q25, radii < q25),
        ("Q2: Lower-Mid (%.1f–%.1f)" % (q25, q50), (radii >= q25) & (radii < q50)),
        ("Q3: Upper-Mid (%.1f–%.1f)" % (q50, q75), (radii >= q50) & (radii < q75)),
        ("Q4: Large Nuclei (>= %.1f)" % q75, radii >= q75),
    ]

    results = []
    y_pred = (y_prob >= threshold).astype(int)
    for label, mask in slices:
        count = int(np.sum(mask))
        if count == 0:
            continue
        yt = y_test[mask]
        yp = y_pred[mask]
        results.append({
            "slice": label,
            "count": count,
            "positive_rate": round(float(np.mean(yt)), 3),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        })
    return results


def evaluate_all_models():
    X_train, X_test, y_train, y_test, dataset_meta = load_real_clinical_dataset()
    candidates = build_candidate_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    cards = {}
    for key, spec in candidates.items():
        est = spec["estimator"]

        # 5-fold cross-validation AUC on training set
        cv_scores = cross_val_score(est, X_train, y_train, cv=cv, scoring="roc_auc")

        t0 = time.perf_counter()
        est.fit(X_train, y_train)
        train_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        y_prob = est.predict_proba(X_test)[:, 1]
        infer_ms = (time.perf_counter() - t1) * 1000.0

        y_pred_default = (y_prob >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_default).ravel()

        fpr, tpr, roc_thresh = roc_curve(y_test, y_prob)
        prec_curve, rec_curve, pr_thresh = precision_recall_curve(y_test, y_prob)

        # Downsample curve points cleanly for lightweight JSON transport
        roc_step = max(1, len(fpr) // 45)
        pr_step = max(1, len(prec_curve) // 45)

        cards[key] = {
            "key": key,
            "name": spec["name"],
            "short_name": spec["short_name"],
            "family": spec["family"],
            "version": spec["version"],
            "hyperparameters": spec["hyperparameters"],
            "model_card_sections": {
                "intended_use": spec["intended_use"],
                "limitations": spec["limitations"],
                "ethical_considerations": spec["ethical_considerations"],
            },
            "operational_stats": {
                "train_time_ms": round(train_ms, 2),
                "inference_time_ms": round(infer_ms, 2),
                "cv_roc_auc_mean": round(float(np.mean(cv_scores)), 4),
                "cv_roc_auc_std": round(float(np.std(cv_scores)), 4),
            },
            "metrics_at_05": {
                "accuracy": round(float(accuracy_score(y_test, y_pred_default)), 4),
                "precision": round(float(precision_score(y_test, y_pred_default, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred_default, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, y_pred_default, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
                "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
                "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
                "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            },
            "curves": {
                "roc": {
                    "fpr": [round(float(x), 4) for x in fpr[::roc_step]],
                    "tpr": [round(float(y), 4) for y in tpr[::roc_step]],
                },
                "pr": {
                    "recall": [round(float(r), 4) for r in rec_curve[::pr_step]],
                    "precision": [round(float(p), 4) for p in prec_curve[::pr_step]],
                },
            },
            "feature_importance": extract_feature_importance(est, dataset_meta["feature_names"]),
            "subgroup_slices": compute_subgroup_slice_metrics(X_test, y_test, y_prob, threshold=0.5),
            "y_test": y_test.tolist(),
            "y_prob": [round(float(p), 5) for p in y_prob],
        }

    return {
        "dataset": dataset_meta,
        "models": cards,
    }
