import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent  # save beside this file

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, RocCurveDisplay
)
from sklearn.pipeline import Pipeline

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


class ClassifierExperiment:
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

        # save inside the same folder as this script
        self.results_path = BASE_DIR / "results"
        self.plots_path = BASE_DIR / "plots"
        self.results_path.mkdir(exist_ok=True)
        self.plots_path.mkdir(exist_ok=True)

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.models = {}
        self.metrics_table = pd.DataFrame()

    def load_data(self):
        data = load_breast_cancer()
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target, name="target")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        self.X_train, self.X_test, self.y_train, self.y_test = X_train, X_test, y_train, y_test
        X_train.assign(target=y_train).to_csv(self.results_path / "train_split.csv", index=False)
        X_test.assign(target=y_test).to_csv(self.results_path / "test_split.csv", index=False)

    def build_models(self):
        lr = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, solver="liblinear"))
        ])

        svc = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, C=1.0, gamma="scale",
                        random_state=self.random_state))
        ])

        rf = Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=None, random_state=self.random_state
            ))
        ])

        self.models = {
            "LogisticRegression": lr,
            "SVC_RBF": svc,
            "RandomForest": rf
        }

    def _evaluate(self, name, model):
        y_pred = model.predict(self.X_test)

        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(self.X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            from sklearn.preprocessing import MinMaxScaler
            scores = model.decision_function(self.X_test).reshape(-1, 1)
            y_proba = MinMaxScaler().fit_transform(scores).ravel()
        else:
            y_proba = y_pred.astype(float)

        scores = {
            "accuracy": accuracy_score(self.y_test, y_pred),
            "precision": precision_score(self.y_test, y_pred, zero_division=0),
            "recall": recall_score(self.y_test, y_pred, zero_division=0),
            "f1": f1_score(self.y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(self.y_test, y_proba),
        }

        cm = confusion_matrix(self.y_test, y_pred)
        pd.DataFrame(cm, index=["Actual_0", "Actual_1"], columns=["Pred_0", "Pred_1"])\
          .to_csv(self.results_path / f"{name}_confusion_matrix.csv")

        # FIX: ensure figure renders before saving
        plt.figure()
        RocCurveDisplay.from_predictions(self.y_test, y_proba)
        plt.title(f"ROC Curve - {name}")
        plt.tight_layout()
        plt.savefig(self.plots_path / f"{name}_roc.png", dpi=150)
        plt.close()

        return scores

    def run(self):
        if any(v is None for v in [self.X_train, self.X_test, self.y_train, self.y_test]):
            self.load_data()
        if not self.models:
            self.build_models()

        rows = []
        for name, model in self.models.items():
            model.fit(self.X_train, self.y_train)
            rows.append({"model": name, **self._evaluate(name, model)})

        self.metrics_table = pd.DataFrame(rows).sort_values(by="f1", ascending=False).reset_index(drop=True)
        self.metrics_table.to_csv(self.results_path / "metrics.csv", index=False)

        best = self.metrics_table.sort_values(by=["f1", "roc_auc"], ascending=False).iloc[0].to_dict()
        summary = {"best_model_by_f1_then_auc": best["model"], "metrics": best}
        (self.results_path / "summary.json").write_text(json.dumps(summary, indent=2))
        return self.metrics_table, summary


def main():
    exp = ClassifierExperiment(test_size=0.2, random_state=42)
    exp.load_data()
    exp.build_models()
    metrics, summary = exp.run()

    print("\n== Metrics ==")
    print(metrics.to_string(index=False))
    print("\n== Best Model (by F1 then AUC) ==")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
