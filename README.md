# AI-Based Network Intrusion Detection

Machine-learning detection of malicious network flows, built as Project 2 of a
four-project AWS/cloud-security portfolio. Combines OT cybersecurity
experience with OMSCS machine-learning practice.

## What it does

- Classifies network flows as **BENIGN** or **ATTACK** with an attack
  probability and severity (LOW / MEDIUM / HIGH).
- Feature schema follows **CIC-IDS2017** (flow duration, packet counts,
  packet-length means, bytes/s, packets/s, SYN/RST/PSH/ACK flag counts,
  down/up ratio).
- Ships with a **synthetic** CIC-style dataset generator (BENIGN, PortScan,
  DDoS, BruteForce, WebAttack) — no real traffic, no OT data.
- Loads a real CIC-IDS2017 CSV (`Label` column; BENIGN vs everything else)
  for training on the public dataset, subject to its usage terms.
- Produces a detection performance report: accuracy, precision, recall, F1,
  confusion matrix, per-attack-type accuracy, top features.

## Results (synthetic demo, held-out test set)

| Metric | Value |
|---|---|
| Accuracy | 0.9586 |
| Precision | 0.9596 |
| Recall | 0.9437 |
| F1 | 0.9516 |
| Test samples | 700 (2,100 train) |

Per-type accuracy: DDoS 1.00, PortScan 1.00, BruteForce 0.97, BENIGN 0.97,
WebAttack 0.83 — WebAttack overlaps benign web traffic most, so it is the
first target for a stronger model (e.g. gradient boosting / random forest).

> Synthetic-data results prove the pipeline end to end; they are not a claim
> about real-world detection rates. Train on CIC-IDS2017 for real numbers.

## Run it (no installs — Python 3 stdlib only)

```bash
python3 -m src.cli demo                       # train + evaluate + live demo
python3 -m src.cli train --csv flows.csv      # train on CIC-IDS2017 CSV
python3 -m src.cli predict --json '{"flow_packets_per_s": 1800, "syn_flag_count": 8}'
python3 tests/test_model.py                   # 3/3 tests
```

## Architecture

```
flows (synthetic generator / CIC-IDS2017 CSV)
  -> feature extraction (12 flow features)
  -> standardisation (train-set mean/std)
  -> logistic regression (pure Python, L2-regularised)
  -> probability + severity -> evaluation report (JSON)
```

Next steps: random-forest/gradient-boosting comparison, CIC-IDS2017 real-data
run, then deploy the scorer as a Lambda behind the Project 1 security
automation (audit-only, free tier).
