# GATE Score Predictor & Study-Gap Finder

I built this project to estimate expected GATE marks (subject-wise and out of 100) and figure out which subjects actually need urgent attention. It works for CS, DA, EC, EE, and ME branches.

Instead of just throwing a single predicted score, the app checks metrics like revision gap, PYQ coverage, topic accuracy, and negative marking loss to point out the main bottleneck for each subject and suggest what to fix first.

## What's inside

- **Dataset (`gate_exam_score_study_gap_5000.csv`):** 5,000 rows covering all 5 branches with subject-wise GATE weightage.
- **Model training (`train_models.py`):** Uses `ColumnTransformer` + `OneHotEncoder` with `HistGradientBoostingRegressor` (for marks) and `HistGradientBoostingClassifier` (for High/Medium/Low study-gap risk), then saves both pipelines with `joblib`.
- **Web App (`app.py`):** A Streamlit dashboard where you can switch branches, use a sample student preset or enter your own numbers, see a marks vs. weightage bar chart, view priority-sorted subjects, and download the report as a CSV.

## Model results (80/20 split)

- **Marks Regressor:** MAE `0.506`, RMSE `0.701`, R² `0.9664`
- **Risk Classifier:** Accuracy `96.1%`, Weighted F1 `0.9609` (Macro F1 `0.941`)

## Folder structure

```text
gate-score-predictor/
├── app.py
├── train_models.py
├── gate_exam_score_study_gap_5000.csv
├── gate_marks_regressor.joblib
├── gate_gap_classifier.joblib
├── requirements.txt
└── README.md
