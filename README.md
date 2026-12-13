# Evaluation Dashboard for Model Cards Using Real Data

An interactive **Model Card Evaluation Dashboard** built with **Scikit-Learn** and **Flask** using the real-world **UCI Breast Cancer Wisconsin (Diagnostic)** dataset (`569` fine-needle aspirate cytology samples across `30` morphological features). It trains four distinct classifiers and transforms raw evaluation outputs into interactive visual diagnostics, subgroup slice audits, and exportable Model Card JSON reports.

## Key Features

- **Real-World Clinical Dataset**: Evaluates models on the UCI Breast Cancer Wisconsin Diagnostic dataset (`sklearn.datasets.load_breast_cancer`), explicitly remapping `Malignant` as the positive class (`1`) so sensitivity/recall directly tracks malignant tumor detection.
- **Multi-Classifier Comparison**: Benchmarks four distinct model families:
  1. **Logistic Regression (L2 Regularized)** — Interpretable linear log-odds baseline
  2. **Random Forest Classifier** — Bagged decision tree ensemble
  3. **Gradient Boosted Trees** — Sequential boosting classifier
  4. **Support Vector Machine (RBF Kernel)** — Non-linear margin classifier
- **Interactive Threshold & Confusion Matrix Simulator**: Adjust the decision threshold (`0.05`–`0.95`) in real time to observe trade-offs between False Negatives (missed malignancies) and False Positives.
- **Model Card Governance & Slice Audits**: Displays intended clinical use, limitations, ethical considerations, top 8 predictive features, and subgroup performance across tumor size quartiles (`mean radius`).
- **One-Click Model Card Export**: Download a structured JSON Model Card for any selected classifier.

## Project Structure

```text
model-card-evaluation-dashboard/
├── app.py                   # Flask server & /api/model-cards + /api/threshold endpoints
├── train.py                 # Standalone training & Model Card artifact generator
├── requirements.txt         # Python dependencies
├── .gitignore               # Git ignore rules
├── src/
│   ├── __init__.py
│   └── evaluate.py          # Real data loader, 4 classifiers, subgroup slice audit & curve metrics
├── templates/
│   └── index.html           # Interactive Model Card dashboard UI
├── static/
│   ├── css/
│   │   └── style.css        # Responsive dark-mode governance & confusion matrix styling
│   └── js/
│       └── model_card.js    # Interactive threshold updates, ROC/PR curves & JSON export
└── artifacts/               # Saved evaluation bundle (model_cards_bundle.joblib)
```

## Quick Start

### 1. Install Dependencies

```bash
git clone https://github.com/harshitabandare08-cmd/model-card-evaluation-dashboard.git
cd model-card-evaluation-dashboard
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate Model Card Artifacts (Optional)

```bash
python train.py
```

*(Note: If you skip this step, `app.py` automatically runs the evaluation pipeline and caches `artifacts/model_cards_bundle.joblib` on startup.)*

### 3. Launch the Dashboard

```bash
python app.py
```

Open **`http://localhost:5000`** in your browser to explore each classifier's Model Card, adjust decision thresholds, inspect ROC/PR curves, and export JSON Model Cards.
