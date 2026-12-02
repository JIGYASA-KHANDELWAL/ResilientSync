#!/bin/bash
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python -m streamlit run app.py --server.address 127.0.0.1
