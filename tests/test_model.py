import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import IntrusionDetector, _flow, synthetic_dataset, train_test_split


def _trained():
    train, test = train_test_split(synthetic_dataset(800, 150))
    return IntrusionDetector().train(train, epochs=200), test


def test_accuracy_above_90():
    model, test = _trained()
    assert model.evaluate(test)["accuracy"] > 0.90


def test_ddos_flagged_benign_passes():
    model, _ = _trained()
    rng = random.Random(5)
    assert model.predict(_flow(rng, "DDoS"))["label"] == "ATTACK"
    assert model.predict(_flow(rng, "BENIGN"))["label"] == "BENIGN"


def test_report_shape():
    model, test = _trained()
    r = model.evaluate(test)
    assert set(r["confusion_matrix"]) == {"tp", "fp", "tn", "fn"}
    assert len(r["top_features"]) == 5
    assert "DDoS" in r["per_type_accuracy"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
