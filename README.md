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
