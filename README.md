# Crop-Robust, Budget-Aware Multi-Stage Retrieval for Reused-Photo Detection in Crop-Insurance Claims

**Advanced Algorithms & Experiential Learning Project — RV College of Engineering**

All source code, algorithms, datasets, experiments (`E1`–`E6`), automated tests, and the 6-page web investigation dashboard live inside [`crop-reuse-detection/`](./crop-reuse-detection/).

## Quick Start

```powershell
cd crop-reuse-detection
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.download_model
python -m scripts.seed_demo
python -m pytest -v
python app.py
```

Open `http://127.0.0.1:5000` in your browser. See [`crop-reuse-detection/README.md`](./crop-reuse-detection/README.md) for complete documentation of Stages 0–6, REST APIs, and E1–E6 benchmarks.
