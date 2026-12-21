"""CLI: python -m src.cli demo | train --csv flows.csv | predict --json '{...}'"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import IntrusionDetector, load_csv, synthetic_dataset, train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_demo():
    rows = synthetic_dataset()
    train, test = train_test_split(rows)
    model = IntrusionDetector().train(train)
    report = model.evaluate(test)
    report["dataset"] = "synthetic CIC-IDS2017-style flows (no real traffic)"
    report["train_samples"], report["test_samples"] = len(train), len(test)
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    model.save(os.path.join(ROOT, "reports", "model.json"))
    with open(os.path.join(ROOT, "reports", "evaluation.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    # Live demo: one benign flow, one DDoS-like flow.
    from src.model import _flow
    import random
    rng = random.Random(99)
    for kind in ["BENIGN", "PortScan", "DDoS", "BruteForce", "WebAttack"]:
        print(kind, "->", model.predict(_flow(rng, kind)))
    return report


def main():
    ap = argparse.ArgumentParser(description="AI network intrusion detection")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    t = sub.add_parser("train"); t.add_argument("--csv", required=True)
    p = sub.add_parser("predict"); p.add_argument("--json", required=True)
    args = ap.parse_args()
    if args.cmd == "demo":
        run_demo()
    elif args.cmd == "train":
        train, test = train_test_split(load_csv(args.csv))
        model = IntrusionDetector().train(train)
        print(json.dumps(model.evaluate(test), indent=2))
        model.save(os.path.join(ROOT, "reports", "model.json"))
    else:
        model = IntrusionDetector.load(os.path.join(ROOT, "reports", "model.json"))
        print(json.dumps(model.predict(json.loads(args.json)), indent=2))


if __name__ == "__main__":
    main()
