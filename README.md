# Network Intrusion Detection System (AIC380 Lab 3)

5-class intrusion detection (Normal, DoS, Probe, R2L, U2R) on NSL-KDD with TensorFlow.

## Setup (Python 3.12 or 3.13)
    pip install -r requirements.txt

## Run (from the project folder)
    python -m src.verify_weights                # reload saved weights, no training (viva demo)
    python -m src.metrics                       # metrics table and plots
    python -m src.gap_analysis                  # seen vs unseen attacks
    python -m src.data_pipeline                 # rebuild splits and preprocessors
    python -m src.baselines.train_baselines     # retrain all 4 (about 40 min on 2 CPU cores)

The data pipeline downloads NSL-KDD into data/ if it is missing.
Retraining or rerunning metrics overwrites saved files; latency depends on the machine.

## Lab 4 (proposed model, ablation, inference)
    python -m src.train_proposed      # train SE-ResMLP-IDS (about 3 min on 2 CPU cores)
    python -m src.ablation_study      # 3 extra variants + delta plot (about 8 min)
    python -m src.compare             # master comparison table, ROC/PR, 5 failure cases
    python -m src.seed_check          # supplementary: other seeds (about 12 min)
    python src/inference.py           # standalone demo: saved weights only, prints prediction + SHAP
    python src/inference.py my_rows.csv   # your own raw rows (41 NSL-KDD columns)
inference.py never reads the dataset or trains; it needs saved_models/ and samples/ only.
