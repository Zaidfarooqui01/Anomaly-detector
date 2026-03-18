"""
model_train.py
==============
Trains an Isolation Forest anomaly detector on extracted features.
Saves the model, scaler, and results to disk.
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

# ── Configuration ──────────────────────────────────────────────────────────────
CONFIG = {
    "features_path": os.path.join("data", "features.csv"),
    "labels_path": os.path.join("data", "anomaly_label.csv"),
    "results_path": os.path.join("data", "results.csv"),
    "model_path": os.path.join("model", "isolation_forest.pkl"),
    "scaler_path": os.path.join("model", "scaler.pkl"),
    "feature_columns": [
        "log_count", "error_count", "warn_count", "info_count",
        "unique_components", "duration_sec", "avg_time_gap", "error_ratio",
    ],
    "n_estimators": 200,
    "contamination": 0.10,
    "random_state": 42,
    "n_jobs": -1,
}


class ModelTrainer:
    """Trains and evaluates an Isolation Forest for anomaly detection."""

    def __init__(self, features_path=None, contamination=None):
        """
        Initialize the ModelTrainer.

        Args:
            features_path: Path to features.csv.
            contamination: Expected fraction of anomalies (0.0–0.5).
        """
        self.features_path = features_path or CONFIG["features_path"]
        self.contamination = contamination or CONFIG["contamination"]
        self.model = None
        self.scaler = None
        self.df = None

    def load_features(self):
        """
        Load the feature CSV file.

        Returns:
            pd.DataFrame of features.
        """
        try:
            self.df = pd.read_csv(self.features_path)
            print(f"[✓] Loaded {len(self.df)} sessions from {self.features_path}")
            return self.df
        except FileNotFoundError:
            print(f"[✗] Features file not found: {self.features_path}")
            print("    Run features.py first.")
            return pd.DataFrame()

    def train(self):
        """
        Scale features and train the Isolation Forest model.

        Updates self.df with anomaly_score and is_anomaly columns.

        Returns:
            The trained IsolationForest instance.
        """
        if self.df is None or self.df.empty:
            self.load_features()
        if self.df is None or self.df.empty:
            return None

        X = self.df[CONFIG["feature_columns"]].values

        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Train Isolation Forest
        self.model = IsolationForest(
            n_estimators=CONFIG["n_estimators"],
            contamination=self.contamination,
            random_state=CONFIG["random_state"],
            n_jobs=CONFIG["n_jobs"],
        )
        self.model.fit(X_scaled)

        # Predict
        self.df["anomaly_score"] = self.model.decision_function(X_scaled)
        self.df["is_anomaly"] = self.model.predict(X_scaled)

        n_anomalies = (self.df["is_anomaly"] == -1).sum()
        pct = n_anomalies / len(self.df) * 100

        print("\n" + "=" * 55)
        print("  ISOLATION FOREST TRAINING RESULTS")
        print("=" * 55)
        print(f"  Total sessions      : {len(self.df)}")
        print(f"  Anomalies detected  : {n_anomalies} ({pct:.1f}%)")
        print(f"  Normal sessions     : {len(self.df) - n_anomalies}")
        print(f"  Contamination param : {self.contamination}")
        print("=" * 55)

        return self.model

    def evaluate_with_labels(self):
        """
        If ground-truth labels exist, merge and print evaluation metrics.

        Returns:
            dict with precision, recall, f1 or None if labels unavailable.
        """
        labels_path = CONFIG["labels_path"]
        if not os.path.exists(labels_path):
            print("[!] No ground-truth labels found. Skipping evaluation.")
            return None

        try:
            labels_df = pd.read_csv(labels_path)
        except Exception as e:
            print(f"[✗] Failed to read labels: {e}")
            return None

        # Merge on block_id / BlockId
        id_col = "BlockId" if "BlockId" in labels_df.columns else "block_id"
        merged = self.df.merge(labels_df, left_on="block_id", right_on=id_col, how="inner")

        if merged.empty:
            print("[!] No matching block IDs between features and labels.")
            return None

        # Convert labels: "Anomaly" → -1, "Normal" → 1
        merged["true_label"] = merged["Label"].apply(lambda x: -1 if x == "Anomaly" else 1)

        y_true = merged["true_label"].values
        y_pred = merged["is_anomaly"].values

        prec = precision_score(y_true, y_pred, pos_label=-1, zero_division=0)
        rec = recall_score(y_true, y_pred, pos_label=-1, zero_division=0)
        f1 = f1_score(y_true, y_pred, pos_label=-1, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=[-1, 1])

        print("\n  EVALUATION (vs ground truth)")
        print("  " + "-" * 40)
        print(f"  Precision : {prec:.4f}")
        print(f"  Recall    : {rec:.4f}")
        print(f"  F1-Score  : {f1:.4f}")
        print(f"\n  Confusion Matrix (rows=true, cols=pred):")
        print(f"              Anomaly  Normal")
        print(f"  Anomaly  :  {cm[0][0]:>6}  {cm[0][1]:>6}")
        print(f"  Normal   :  {cm[1][0]:>6}  {cm[1][1]:>6}")
        print("  " + "-" * 40)

        return {"precision": prec, "recall": rec, "f1": f1}

    def save(self):
        """Save model, scaler, and results to disk."""
        os.makedirs("model", exist_ok=True)
        os.makedirs("data", exist_ok=True)

        try:
            joblib.dump(self.model, CONFIG["model_path"])
            print(f"[✓] Model saved → {CONFIG['model_path']}")
        except Exception as e:
            print(f"[✗] Model save failed: {e}")

        try:
            joblib.dump(self.scaler, CONFIG["scaler_path"])
            print(f"[✓] Scaler saved → {CONFIG['scaler_path']}")
        except Exception as e:
            print(f"[✗] Scaler save failed: {e}")

        try:
            self.df.to_csv(CONFIG["results_path"], index=False)
            print(f"[✓] Results saved → {CONFIG['results_path']}")
        except Exception as e:
            print(f"[✗] Results save failed: {e}")


def run_training(features_path=None, contamination=None):
    """
    Convenience function: load features, train, evaluate, and save.

    Args:
        features_path: Path to features.csv.
        contamination: Anomaly contamination ratio.

    Returns:
        pd.DataFrame with results (including anomaly scores).
    """
    trainer = ModelTrainer(features_path, contamination)
    trainer.load_features()
    trainer.train()
    trainer.evaluate_with_labels()
    trainer.save()
    return trainer.df


if __name__ == "__main__":
    run_training()
