"""
lstm_model.py
=============
Optional LSTM Autoencoder for anomaly detection using PyTorch.
Complements the primary Isolation Forest model.
"""

import os
import numpy as np
import pandas as pd

# ── Configuration ──────────────────────────────────────────────────────────────
CONFIG = {
    "features_path": os.path.join("data", "features.csv"),
    "model_save_path": os.path.join("model", "lstm_autoencoder.pt"),
    "feature_columns": [
        "log_count", "error_count", "warn_count", "info_count",
        "unique_components", "duration_sec", "avg_time_gap", "error_ratio",
    ],
    "input_dim": 8,
    "hidden_dim": 32,
    "num_layers": 2,
    "seq_len": 10,
    "epochs": 50,
    "learning_rate": 0.001,
    "batch_size": 32,
    "threshold_sigma": 2,
}

# ── PyTorch imports (optional — graceful fallback) ────────────────────────────
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[!] PyTorch not installed. LSTM Autoencoder will be unavailable.")


# ── Model Definition ──────────────────────────────────────────────────────────
if TORCH_AVAILABLE:

    class LSTMAutoencoder(nn.Module):
        """
        LSTM-based Autoencoder for sequence anomaly detection.

        Architecture:
            Encoder: LSTM(input_dim → hidden_dim)
            Decoder: LSTM(hidden_dim → hidden_dim)
            Output:  Linear(hidden_dim → input_dim)
        """

        def __init__(self, input_dim=None, hidden_dim=None, num_layers=None):
            """
            Initialize the LSTM Autoencoder.

            Args:
                input_dim:  Number of input features.
                hidden_dim: LSTM hidden state size.
                num_layers: Number of stacked LSTM layers.
            """
            super(LSTMAutoencoder, self).__init__()
            self.input_dim = input_dim or CONFIG["input_dim"]
            self.hidden_dim = hidden_dim or CONFIG["hidden_dim"]
            self.num_layers = num_layers or CONFIG["num_layers"]

            # Encoder
            self.encoder = nn.LSTM(
                input_size=self.input_dim,
                hidden_size=self.hidden_dim,
                num_layers=self.num_layers,
                batch_first=True,
            )

            # Decoder
            self.decoder = nn.LSTM(
                input_size=self.hidden_dim,
                hidden_size=self.hidden_dim,
                num_layers=self.num_layers,
                batch_first=True,
            )

            # Output projection
            self.output_layer = nn.Linear(self.hidden_dim, self.input_dim)

        def forward(self, x):
            """
            Forward pass: encode → decode → reconstruct.

            Args:
                x: Tensor of shape (batch, seq_len, input_dim).

            Returns:
                Reconstructed tensor of same shape as x.
            """
            # Encode
            enc_out, (hidden, cell) = self.encoder(x)

            # Use the encoder's last hidden state to initialise decoder
            # Repeat hidden representation for each time step
            dec_input = enc_out  # feed encoder outputs as decoder inputs
            dec_out, _ = self.decoder(dec_input, (hidden, cell))

            # Project back to input dimension
            reconstruction = self.output_layer(dec_out)
            return reconstruction


class LSTMTrainer:
    """Handles training and inference for the LSTM Autoencoder."""

    def __init__(self, features_path=None):
        """
        Initialize the LSTMTrainer.

        Args:
            features_path: Path to features.csv.
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for LSTMTrainer. Install it with: pip install torch")

        self.features_path = features_path or CONFIG["features_path"]
        self.model = LSTMAutoencoder()
        self.threshold = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

    def prepare_sequences(self, df, seq_len=None):
        """
        Convert feature DataFrame into overlapping sliding-window sequences.

        Args:
            df: DataFrame with feature columns.
            seq_len: Length of each sequence window.

        Returns:
            np.ndarray of shape (n_sequences, seq_len, n_features).
        """
        seq_len = seq_len or CONFIG["seq_len"]
        features = df[CONFIG["feature_columns"]].values.astype(np.float32)

        # Normalise
        mean = features.mean(axis=0)
        std = features.std(axis=0) + 1e-8
        features = (features - mean) / std

        sequences = []
        for i in range(len(features) - seq_len + 1):
            sequences.append(features[i : i + seq_len])

        return np.array(sequences) if sequences else np.empty((0, seq_len, len(CONFIG["feature_columns"])))

    def train(self, epochs=None, lr=None):
        """
        Train the LSTM Autoencoder on the feature data.
        Trains only on sessions that appear normal (no ground-truth anomalies).

        Args:
            epochs: Number of training epochs.
            lr:     Learning rate.
        """
        epochs = epochs or CONFIG["epochs"]
        lr = lr or CONFIG["learning_rate"]

        try:
            df = pd.read_csv(self.features_path)
        except FileNotFoundError:
            print(f"[✗] Features not found: {self.features_path}")
            return

        # Try to filter to normal-only training data
        labels_path = os.path.join("data", "anomaly_label.csv")
        if os.path.exists(labels_path):
            labels = pd.read_csv(labels_path)
            id_col = "BlockId" if "BlockId" in labels.columns else "block_id"
            merged = df.merge(labels, left_on="block_id", right_on=id_col, how="left")
            train_df = merged[merged["Label"] != "Anomaly"]
            train_df = train_df[CONFIG["feature_columns"] + ["block_id"]]
        else:
            train_df = df

        sequences = self.prepare_sequences(train_df)
        if len(sequences) == 0:
            print("[!] Not enough data to create sequences.")
            return

        dataset = TensorDataset(torch.FloatTensor(sequences))
        loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        self.model.train()
        print(f"\n[LSTM] Training for {epochs} epochs on {len(sequences)} sequences ...")

        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                recon = self.model(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * batch.size(0)

            avg_loss = total_loss / len(sequences)
            if epoch % 10 == 0 or epoch == 1:
                print(f"  Epoch {epoch:>3}/{epochs} — Loss: {avg_loss:.6f}")

        # Compute threshold on training data
        self.model.eval()
        with torch.no_grad():
            all_seqs = torch.FloatTensor(sequences).to(self.device)
            recon = self.model(all_seqs)
            errors = ((all_seqs - recon) ** 2).mean(dim=(1, 2)).cpu().numpy()

        self.threshold = errors.mean() + CONFIG["threshold_sigma"] * errors.std()
        print(f"[LSTM] Threshold set at: {self.threshold:.6f}")

        # Save model
        os.makedirs("model", exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "threshold": self.threshold,
        }, CONFIG["model_save_path"])
        print(f"[✓] LSTM model saved → {CONFIG['model_save_path']}")

    def detect(self, df):
        """
        Run anomaly detection on the given DataFrame using reconstruction error.

        Args:
            df: DataFrame with feature columns.

        Returns:
            pd.DataFrame with added reconstruction_error and is_anomaly_lstm columns.
        """
        if self.threshold is None:
            print("[!] Model not trained or threshold not set.")
            return df

        sequences = self.prepare_sequences(df)
        if len(sequences) == 0:
            print("[!] Not enough data for detection sequences.")
            return df

        self.model.eval()
        with torch.no_grad():
            all_seqs = torch.FloatTensor(sequences).to(self.device)
            recon = self.model(all_seqs)
            errors = ((all_seqs - recon) ** 2).mean(dim=(1, 2)).cpu().numpy()

        # Map sequence errors back to individual sessions
        seq_len = CONFIG["seq_len"]
        n_sessions = len(df)
        session_errors = np.zeros(n_sessions)
        counts = np.zeros(n_sessions)

        for i, err in enumerate(errors):
            for j in range(seq_len):
                idx = i + j
                if idx < n_sessions:
                    session_errors[idx] += err
                    counts[idx] += 1

        counts[counts == 0] = 1
        session_errors /= counts

        result_df = df.copy()
        result_df["reconstruction_error"] = session_errors
        result_df["is_anomaly_lstm"] = session_errors > self.threshold

        n_anom = result_df["is_anomaly_lstm"].sum()
        print(f"[LSTM] Detected {n_anom} anomalies out of {n_sessions} sessions")
        return result_df


def run_lstm_pipeline(features_path=None):
    """
    Convenience function: train LSTM and run detection.

    Args:
        features_path: Path to features.csv.

    Returns:
        pd.DataFrame with LSTM anomaly results, or None if PyTorch unavailable.
    """
    if not TORCH_AVAILABLE:
        print("[!] Skipping LSTM pipeline — PyTorch not installed.")
        return None

    trainer = LSTMTrainer(features_path)
    trainer.train()

    try:
        df = pd.read_csv(features_path or CONFIG["features_path"])
    except FileNotFoundError:
        return None

    return trainer.detect(df)


if __name__ == "__main__":
    run_lstm_pipeline()
