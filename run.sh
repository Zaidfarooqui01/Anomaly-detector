#!/usr/bin/env bash
# run.sh — Execute the full AI System Anomaly Detector pipeline
# Usage: bash run.sh

set -e

echo "╔══════════════════════════════════════════════════╗"
echo "║   🔍 AI System Anomaly Detector — Pipeline       ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

echo "[1/6] Generating sample data..."
python generate_sample.py
echo ""

echo "[2/6] Parsing log files..."
python log_parser.py
echo ""

echo "[3/6] Extracting features..."
python features.py
echo ""

echo "[4/6] Training Isolation Forest model..."
python model_train.py
echo ""

echo "[5/6] Running evaluation..."
python evaluate.py
echo ""

echo "[6/6] Launching Streamlit dashboard..."
echo "       Open http://localhost:8501 in your browser"
echo ""
streamlit run app.py
