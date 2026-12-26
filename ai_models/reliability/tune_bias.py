# PURPOSE: Tune per-class log-bias on VALIDATION probabilities only; honest 5-fold estimate.
# INPUT:   outputs_v3/val_probs_<TAG>.npy and val_labels_<TAG>.npy (from the Kaggle run).
# OUTPUT:  outputs_v3/bias_<TAG>.json ({"bias": {...}}) and a before/after report on screen.
# USED BY: inference.py, evaluate_v3.py (later). Never touches the test set.
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold

TAG = sys.argv[1] if len(sys.argv) > 1 else "v3"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs_v3"
CLASSES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
K = len(CLASSES)

probs = np.load(OUT / ("val_probs_%s.npy" % TAG))
y = np.load(OUT / ("val_labels_%s.npy" % TAG))
logp = np.log(np.clip(probs, 1e-7, 1.0))
print("Validation samples:", len(y), "| tag:", TAG)

# Candidate bias values, tried from smallest |value| first so ties keep the bias small.
GRID = sorted(np.linspace(-2.0, 2.0, 41), key=abs)


def bal(lp, yy, b):
    return balanced_accuracy_score(yy, (lp + b).argmax(1))


def tune_bias(lp, yy, rounds=3):
    b = np.zeros(K)
    for _ in range(rounds):
        for c in range(K):
            best_v, best_g = -1.0, b[c]
            for g in GRID:
                b2 = b.copy()
                b2[c] = g
                v = bal(lp, yy, b2)
                if v > best_v + 1e-9:
                    best_v, best_g = v, g
            b[c] = best_g
    return b


def report(name, pred):
    rec = recall_score(y, pred, labels=list(range(K)), average=None, zero_division=0)
    print("%-28s acc %.4f | bal_acc %.4f" % (name, (pred == y).mean(), balanced_accuracy_score(y, pred)))
    print("   recall:", " ".join("%s=%.2f" % (c, r) for c, r in zip(CLASSES, rec)))


report("PLAIN (no bias)", logp.argmax(1))

# Honest estimate: tune on 4 folds, predict the 5th, repeat.
oof = np.zeros(len(y), dtype=int)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for tr, te in skf.split(logp, y):
    b = tune_bias(logp[tr], y[tr])
    oof[te] = (logp[te] + b).argmax(1)
report("BIAS, 5-fold out-of-fold", oof)

# Final bias from all validation (this is the one that gets saved).
b_final = tune_bias(logp, y)
report("BIAS, tuned+scored on val", (logp + b_final).argmax(1))
print("   (last line is optimistic; the out-of-fold line is the honest one)")

with open(OUT / ("bias_%s.json" % TAG), "w") as f:
    json.dump({"bias": {c: float(v) for c, v in zip(CLASSES, b_final)}}, f, indent=2)
print("Bias:", {c: round(float(v), 2) for c, v in zip(CLASSES, b_final)})
print("Saved:", OUT / ("bias_%s.json" % TAG))