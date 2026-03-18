"""
features.py
============
Extracts 8 engineered features per block session from parsed HDFS logs.
Features are designed to capture normal vs. anomalous session behaviour.
"""

import os
import pandas as pd
import numpy as np

# ── Configuration ──────────────────────────────────────────────────────────────
CONFIG = {
    "input_path": os.path.join("data", "parsed_logs.csv"),
    "output_path": os.path.join("data", "features.csv"),
    "feature_columns": [
        "log_count",
        "error_count",
        "warn_count",
        "info_count",
        "unique_components",
        "duration_sec",
        "avg_time_gap",
        "error_ratio",
    ],
}


class FeatureExtractor:
    """Extracts session-level features from parsed HDFS log data."""

    def __init__(self, input_path=None):
        """
        Initialize the FeatureExtractor.

        Args:
            input_path: Path to parsed_logs.csv. Defaults to data/parsed_logs.csv.
        """
        self.input_path = input_path or CONFIG["input_path"]
        self.features_df = None

    def load_data(self):
        """
        Load the parsed logs CSV.

        Returns:
            pd.DataFrame of parsed logs.
        """
        try:
            df = pd.read_csv(self.input_path, parse_dates=["timestamp"])
            print(f"[✓] Loaded {len(df)} parsed log entries from {self.input_path}")
            return df
        except FileNotFoundError:
            print(f"[✗] File not found: {self.input_path}")
            print("    Run log_parser.py first.")
            return pd.DataFrame()

    def extract(self):
        """
        Group logs by block_id and compute 8 features per session.

        Returns:
            pd.DataFrame with block_id + 8 feature columns.
        """
        df = self.load_data()
        if df.empty:
            return pd.DataFrame()

        # Ensure timestamp is datetime
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        grouped = df.groupby("block_id")

        features = grouped.apply(self._compute_block_features, include_groups=False)
        features = features.reset_index()

        # Fill any NaN values with 0
        features = features.fillna(0)

        self.features_df = features
        self._print_statistics()
        return self.features_df

    @staticmethod
    def _compute_block_features(group):
        """
        Compute 8 engineered features for a single block session.

        Args:
            group: pd.DataFrame slice for one block_id.

        Returns:
            pd.Series with the 8 feature values.
        """
        log_count = len(group)
        error_count = (group["level"] == "ERROR").sum()
        warn_count = (group["level"] == "WARN").sum()
        info_count = (group["level"] == "INFO").sum()
        unique_components = group["component"].nunique()

        # Duration in seconds
        timestamps = group["timestamp"].sort_values()
        if len(timestamps) > 1:
            duration_sec = (timestamps.iloc[-1] - timestamps.iloc[0]).total_seconds()
            time_gaps = timestamps.diff().dt.total_seconds().dropna()
            avg_time_gap = time_gaps.mean() if len(time_gaps) > 0 else 0.0
        else:
            duration_sec = 0.0
            avg_time_gap = 0.0

        error_ratio = error_count / log_count if log_count > 0 else 0.0

        return pd.Series({
            "log_count": log_count,
            "error_count": error_count,
            "warn_count": warn_count,
            "info_count": info_count,
            "unique_components": unique_components,
            "duration_sec": duration_sec,
            "avg_time_gap": avg_time_gap,
            "error_ratio": error_ratio,
        })

    def _print_statistics(self):
        """Print descriptive statistics for the extracted features."""
        if self.features_df is None or self.features_df.empty:
            return

        print("\n" + "=" * 60)
        print("  FEATURE STATISTICS")
        print("=" * 60)
        stats = self.features_df[CONFIG["feature_columns"]].describe().T
        stats = stats[["mean", "std", "min", "max"]]
        print(stats.to_string())
        print("=" * 60)
        print(f"  Total sessions (blocks): {len(self.features_df)}")
        print("=" * 60)

    def save(self, output_path=None):
        """
        Save the features DataFrame to CSV.

        Args:
            output_path: Destination path. Defaults to data/features.csv.
        """
        if self.features_df is None or self.features_df.empty:
            print("[!] Nothing to save. Run extract() first.")
            return

        out = output_path or CONFIG["output_path"]
        os.makedirs(os.path.dirname(out), exist_ok=True)

        try:
            self.features_df.to_csv(out, index=False)
            print(f"[✓] Saved features → {out}")
        except IOError as e:
            print(f"[✗] Failed to save: {e}")


def run_feature_extraction(input_path=None):
    """
    Convenience function: extract features and save.

    Args:
        input_path: Path to parsed_logs.csv. None uses the default.

    Returns:
        pd.DataFrame of features.
    """
    extractor = FeatureExtractor(input_path)
    df = extractor.extract()
    extractor.save()
    return df


if __name__ == "__main__":
    run_feature_extraction()
