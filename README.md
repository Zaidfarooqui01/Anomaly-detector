# 🔍 AI System Anomaly Detector

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E?logo=scikit-learn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

## 📖 Project Description

**AI System Anomaly Detector** is an end-to-end machine learning application that parses server and HDFS log files, extracts session-level features, detects anomalies using an **Isolation Forest** algorithm, and presents results through an interactive **Streamlit** dashboard with real-time visualisations powered by **Plotly**.

The system ingests raw log data (or accepts user-uploaded files), automatically extracts 8 engineered features per block session, and flags suspicious sessions that deviate from normal behaviour. An optional **LSTM Autoencoder** model provides a secondary deep-learning-based detection path using sequence reconstruction error. The dashboard displays KPI metrics, anomaly timelines, error distributions, correlation heatmaps, and a detailed anomaly table — everything needed for rapid incident response.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Raw Log File                        │
│               (HDFS.log / uploaded .log)                │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
            ┌─────────────────────┐
            │   log_parser.py     │  Regex parsing
            │   LogParser class   │  Block ID extraction
            └─────────┬───────────┘
                      │
                      ▼
            ┌─────────────────────┐
            │   features.py       │  8 engineered features
            │   FeatureExtractor  │  per block session
            └─────────┬───────────┘
                      │
              ┌───────┴───────┐
              ▼               ▼
   ┌──────────────────┐  ┌──────────────────┐
   │  model_train.py  │  │  lstm_model.py   │
   │  Isolation Forest│  │  LSTM Autoencoder│
   │  (primary)       │  │  (optional)      │
   └────────┬─────────┘  └────────┬─────────┘
            │                     │
            └──────────┬──────────┘
                       ▼
            ┌─────────────────────┐
            │   evaluate.py       │  ROC, F1, Confusion Matrix
            └─────────┬───────────┘
                      │
                      ▼
            ┌─────────────────────┐
            │       app.py        │  Streamlit Dashboard
            │   (Plotly charts)   │  Real-time visualisation
            └─────────────────────┘
```

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/anomaly-detector.git
cd anomaly-detector
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the full pipeline

```bash
python generate_sample.py    # Generate synthetic sample data
python log_parser.py         # Parse logs into structured CSV
python features.py           # Extract ML features
python model_train.py        # Train Isolation Forest model
python evaluate.py           # Generate evaluation metrics
```

### 5. Launch the dashboard

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

> **💡 Quick Start:** You can skip steps 4 above — the Streamlit app will automatically run the entire pipeline on first launch if model files don't exist.

---

## 📊 How to Use

1. **Launch the app** with `streamlit run app.py`
2. **Upload a log file** (`.log` or `.txt`) via the sidebar, or use the built-in sample data
3. **Adjust anomaly sensitivity** using the contamination slider (0.01–0.30)
4. **Click "Run Detection"** to process uploaded files
5. **Explore results** across the 6 dashboard sections:
   - KPI metrics cards
   - Anomaly score timeline (scatter plot)
   - Error count distribution (bar chart)
   - Classification split (pie chart)
   - Flagged anomalous sessions (sortable table)
   - Feature correlation heatmap

---

## 📂 Dataset Information

This project is designed for the **HDFS_v1** log dataset:

| Property | Details |
|----------|---------|
| **Name** | HDFS Log Dataset v1 |
| **Source** | [LogHub - HDFS](https://github.com/logpai/loghub) |
| **Size** | ~1.6 GB (11M+ lines) |
| **Format** | Raw text log file |
| **Labels** | `anomaly_label.csv` (Normal/Anomaly per block) |
| **Blocks** | ~575,000 unique block sessions |

> A **synthetic sample** (2000 lines) is included in `sample_data/` for immediate use without downloading the full dataset.

---

## 🧠 Model Explanation

### Isolation Forest

Isolation Forest detects anomalies by isolating observations. The algorithm works by:

1. **Randomly selecting a feature** and a split value
2. **Recursively partitioning** the data into sub-trees
3. **Anomalies are isolated quickly** (fewer splits needed) because they are rare and different
4. The **path length** from root to the isolated point is the anomaly score — shorter paths indicate anomalies

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `n_estimators` | 200 | Number of isolation trees |
| `contamination` | 0.10 | Expected anomaly fraction |
| `random_state` | 42 | Reproducibility |

### LSTM Autoencoder (Optional)

The LSTM Autoencoder learns to reconstruct normal log sequences. Anomalies produce high reconstruction error because the model hasn't learned their patterns.

---

## 📸 Screenshots

> Screenshots will be added after first deployment.

---

## ☁️ Deployment — Streamlit Community Cloud

1. Push this repo to **GitHub**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **"New app"** → select your repo → set `app.py` as main file
4. Click **Deploy** — no config changes needed!

The app is designed with relative paths, cached data loading, and auto-pipeline execution for zero-config cloud deployment.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|------------|---------|
| **Python 3.9+** | Core language |
| **Streamlit** | Interactive web dashboard |
| **Plotly** | Interactive charts & visualisations |
| **scikit-learn** | Isolation Forest, metrics, preprocessing |
| **PyTorch** | LSTM Autoencoder model |
| **pandas** | Data manipulation & analysis |
| **NumPy** | Numerical computing |
| **matplotlib** | Static plots (ROC curve) |
| **seaborn** | Confusion matrix heatmap |
| **joblib** | Model serialisation |

---

## 📁 Project Structure

```
anomaly-detector/
├── data/                       # Generated data files
│   ├── parsed_logs.csv         # Output of log_parser.py
│   ├── features.csv            # Output of features.py
│   ├── results.csv             # Final predictions with scores
│   ├── anomaly_label.csv       # Ground truth labels
│   ├── metrics_summary.json    # Evaluation metrics
│   ├── roc_curve.png           # ROC curve plot
│   └── confusion_matrix.png   # Confusion matrix plot
├── model/                      # Saved trained models
│   ├── isolation_forest.pkl
│   ├── scaler.pkl
│   └── lstm_autoencoder.pt
├── sample_data/
│   └── sample_HDFS.log         # Synthetic sample (2000 lines)
├── .streamlit/
│   └── config.toml             # Dark theme config
├── generate_sample.py          # Synthetic data generator
├── log_parser.py               # Log file parser
├── features.py                 # Feature engineering
├── model_train.py              # Isolation Forest training
├── lstm_model.py               # LSTM Autoencoder (optional)
├── evaluate.py                 # Evaluation & metrics
├── app.py                      # Streamlit dashboard
├── requirements.txt            # Python dependencies
├── run.sh                      # Pipeline runner script
└── README.md                   # This file
```

---

## 👤 Author

**B.Tech Project** — AI System Anomaly Detector

---

## 📄 License

This project is licensed under the MIT License.
