"""AI-based network intrusion detection.

Pure-stdlib logistic regression so the demo runs anywhere with no installs.
Feature names follow the CIC-IDS2017 flow schema; the bundled data is
synthetic (no real traffic, no OT data). A real CIC-IDS2017 CSV with a
``Label`` column can be loaded with :func:`load_csv`.
"""
from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass, field

FEATURES = [
    "flow_duration", "total_fwd_packets", "total_bwd_packets",
    "fwd_packet_length_mean", "bwd_packet_length_mean", "flow_bytes_per_s",
    "flow_packets_per_s", "syn_flag_count", "rst_flag_count",
    "psh_flag_count", "ack_flag_count", "down_up_ratio",
]
# Map CIC-IDS2017 CSV headers -> internal names.
CIC_COLUMNS = {
    "Flow Duration": "flow_duration",
    "Total Fwd Packets": "total_fwd_packets",
    "Total Backward Packets": "total_bwd_packets",
    "Fwd Packet Length Mean": "fwd_packet_length_mean",
    "Bwd Packet Length Mean": "bwd_packet_length_mean",
    "Flow Bytes/s": "flow_bytes_per_s",
    "Flow Packets/s": "flow_packets_per_s",
    "SYN Flag Count": "syn_flag_count",
    "RST Flag Count": "rst_flag_count",
    "PSH Flag Count": "psh_flag_count",
    "ACK Flag Count": "ack_flag_count",
    "Down/Up Ratio": "down_up_ratio",
}
ATTACK_TYPES = ["PortScan", "DDoS", "BruteForce", "WebAttack"]


def _flow(rng: random.Random, kind: str) -> dict:
    if kind == "BENIGN":
        f = dict(flow_duration=rng.gauss(2e6, 8e5), total_fwd_packets=rng.gauss(18, 7),
                 total_bwd_packets=rng.gauss(16, 6), fwd_packet_length_mean=rng.gauss(420, 140),
                 bwd_packet_length_mean=rng.gauss(680, 200), flow_bytes_per_s=rng.gauss(9000, 3500),
                 flow_packets_per_s=rng.gauss(22, 8), syn_flag_count=rng.choice([0, 1, 1]),
                 rst_flag_count=rng.choice([0, 0, 1]), psh_flag_count=rng.gauss(4, 2),
                 ack_flag_count=rng.gauss(14, 5), down_up_ratio=rng.gauss(1.1, 0.4))
    elif kind == "PortScan":
        f = dict(flow_duration=rng.gauss(3e4, 2e4), total_fwd_packets=rng.gauss(2, 1),
                 total_bwd_packets=rng.gauss(1, 1), fwd_packet_length_mean=rng.gauss(60, 15),
                 bwd_packet_length_mean=rng.gauss(40, 20), flow_bytes_per_s=rng.gauss(2500, 1200),
                 flow_packets_per_s=rng.gauss(90, 35), syn_flag_count=rng.gauss(1, 0.3),
                 rst_flag_count=rng.gauss(1, 0.4), psh_flag_count=0,
                 ack_flag_count=rng.gauss(0.5, 0.5), down_up_ratio=rng.gauss(0.2, 0.15))
    elif kind == "DDoS":
        f = dict(flow_duration=rng.gauss(6e5, 2.5e5), total_fwd_packets=rng.gauss(900, 300),
                 total_bwd_packets=rng.gauss(40, 20), fwd_packet_length_mean=rng.gauss(120, 40),
                 bwd_packet_length_mean=rng.gauss(90, 40), flow_bytes_per_s=rng.gauss(2.2e5, 8e4),
                 flow_packets_per_s=rng.gauss(1800, 600), syn_flag_count=rng.gauss(8, 3),
                 rst_flag_count=rng.gauss(2, 1), psh_flag_count=rng.gauss(1, 1),
                 ack_flag_count=rng.gauss(30, 12), down_up_ratio=rng.gauss(0.05, 0.03))
    elif kind == "BruteForce":
        f = dict(flow_duration=rng.gauss(4e6, 1.2e6), total_fwd_packets=rng.gauss(140, 45),
                 total_bwd_packets=rng.gauss(130, 40), fwd_packet_length_mean=rng.gauss(180, 50),
                 bwd_packet_length_mean=rng.gauss(220, 60), flow_bytes_per_s=rng.gauss(6500, 2000),
                 flow_packets_per_s=rng.gauss(38, 10), syn_flag_count=rng.gauss(6, 2),
                 rst_flag_count=rng.gauss(5, 2), psh_flag_count=rng.gauss(60, 18),
                 ack_flag_count=rng.gauss(120, 35), down_up_ratio=rng.gauss(0.95, 0.2))
    else:  # WebAttack
        f = dict(flow_duration=rng.gauss(1.2e6, 5e5), total_fwd_packets=rng.gauss(45, 15),
                 total_bwd_packets=rng.gauss(38, 12), fwd_packet_length_mean=rng.gauss(950, 280),
                 bwd_packet_length_mean=rng.gauss(1400, 420), flow_bytes_per_s=rng.gauss(48000, 16000),
                 flow_packets_per_s=rng.gauss(55, 16), syn_flag_count=1,
                 rst_flag_count=rng.choice([0, 1]), psh_flag_count=rng.gauss(20, 7),
                 ack_flag_count=rng.gauss(36, 11), down_up_ratio=rng.gauss(1.6, 0.5))
    return {k: max(0.0, float(v)) for k, v in f.items()}


def synthetic_dataset(n_benign: int = 1600, n_per_attack: int = 300, seed: int = 42):
    rng = random.Random(seed)
    rows = [(_flow(rng, "BENIGN"), 0, "BENIGN") for _ in range(n_benign)]
    for kind in ATTACK_TYPES:
        rows += [(_flow(rng, kind), 1, kind) for _ in range(n_per_attack)]
    rng.shuffle(rows)
    return rows


def load_csv(path: str):
    """Load a CIC-IDS2017-style CSV. Label BENIGN -> 0, anything else -> 1."""
    rows = []
    with open(path, newline="", encoding="utf-8", errors="ignore") as fh:
        for rec in csv.DictReader(fh):
            rec = {(k or "").strip(): v for k, v in rec.items()}
            label = (rec.get("Label") or "BENIGN").strip()
            feats = {}
            for cic, name in CIC_COLUMNS.items():
                try:
                    v = float(rec.get(cic, 0) or 0)
                except ValueError:
                    v = 0.0
                feats[name] = v if math.isfinite(v) else 0.0
            rows.append((feats, 0 if label.upper() == "BENIGN" else 1, label))
    return rows


@dataclass
class IntrusionDetector:
    means: list = field(default_factory=list)
    stds: list = field(default_factory=list)
    weights: list = field(default_factory=list)
    bias: float = 0.0
    threshold: float = 0.5

    def _vec(self, feats: dict) -> list:
        return [(feats.get(f, 0.0) - m) / s for f, m, s in zip(FEATURES, self.means, self.stds)]

    def train(self, rows, epochs: int = 300, lr: float = 0.15, l2: float = 1e-4):
        cols = [[r[0].get(f, 0.0) for r in rows] for f in FEATURES]
        self.means = [sum(c) / len(c) for c in cols]
        self.stds = [(sum((x - m) ** 2 for x in c) / len(c)) ** 0.5 or 1.0
                     for c, m in zip(cols, self.means)]
        X = [self._vec(r[0]) for r in rows]
        y = [r[1] for r in rows]
        w, b, n = [0.0] * len(FEATURES), 0.0, len(rows)
        for _ in range(epochs):
            gw, gb = [0.0] * len(w), 0.0
            for xi, yi in zip(X, y):
                p = 1.0 / (1.0 + math.exp(-(sum(a * c for a, c in zip(w, xi)) + b)))
                d = p - yi
                for j in range(len(w)):
                    gw[j] += d * xi[j]
                gb += d
            for j in range(len(w)):
                w[j] -= lr * (gw[j] / n + l2 * w[j])
            b -= lr * gb / n
        self.weights, self.bias = w, b
        return self

    def predict_proba(self, feats: dict) -> float:
        z = sum(a * c for a, c in zip(self.weights, self._vec(feats))) + self.bias
        return 1.0 / (1.0 + math.exp(-z))

    def predict(self, feats: dict) -> dict:
        p = self.predict_proba(feats)
        return {"label": "ATTACK" if p >= self.threshold else "BENIGN",
                "attack_probability": round(p, 4),
                "severity": "HIGH" if p >= 0.9 else "MEDIUM" if p >= self.threshold else "LOW"}

    def evaluate(self, rows) -> dict:
        tp = fp = tn = fn = 0
        per_type: dict = {}
        for feats, y, kind in rows:
            pred = 1 if self.predict_proba(feats) >= self.threshold else 0
            tp += pred == 1 and y == 1; fp += pred == 1 and y == 0
            tn += pred == 0 and y == 0; fn += pred == 0 and y == 1
            s = per_type.setdefault(kind, [0, 0]); s[0] += pred == y; s[1] += 1
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        return {
            "samples": len(rows), "accuracy": round((tp + tn) / len(rows), 4),
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "per_type_accuracy": {k: round(a / b, 4) for k, (a, b) in sorted(per_type.items())},
            "top_features": [f for f, _ in sorted(
                zip(FEATURES, self.weights), key=lambda t: -abs(t[1]))[:5]],
        }

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"means": self.means, "stds": self.stds, "weights": self.weights,
                       "bias": self.bias, "threshold": self.threshold,
                       "features": FEATURES}, fh, indent=2)

    @classmethod
    def load(cls, path: str):
        d = json.load(open(path, encoding="utf-8"))
        return cls(d["means"], d["stds"], d["weights"], d["bias"], d["threshold"])


def train_test_split(rows, test_ratio: float = 0.25, seed: int = 7):
    rng = random.Random(seed)
    idx = list(range(len(rows))); rng.shuffle(idx)
    cut = int(len(rows) * (1 - test_ratio))
    return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]
