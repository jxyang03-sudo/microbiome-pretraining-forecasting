"""Random rehearsal on synthetic people: A with informative and with uninformative other visits (M2 and TPG).

Informative: each person has a stable profile, so the linked arm can beat the single arm on the pretext task.
Uninformative: visits are independent, so neither arm may gain from other visits beyond noise.
Reports the paired pretext losses only; small models need not reach significance.
"""
import argparse
import json
from unittest import mock

import numpy as np
import torch

from . import pretrain as PT, stopping, synthetic


def one(signal, model, seed, steps):
    cohort = synthetic.make(n_pool=120, n_down=100, taxa=10, signal=signal, seed=seed)
    space, enc = synthetic.encoded(cohort)
    with mock.patch.object(stopping, "MIN_STEPS", 64):
        run = PT.Run(cohort, space, enc, "A", model, seed % 3)
    for _ in range(steps):
        run.advance()
    linked, single = (PT.panel_loss(n, run.panel, a, False) for a, n in enumerate(run.nets))
    return (linked - single) / single


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=384)
    a = ap.parse_args()
    torch.set_num_threads(2)
    for model in ("M2", "TPG"):
        for signal in (2.0, 0.0):
            d = [one(signal, model, s, a.steps) for s in range(a.seeds)]
            print(json.dumps({"model": model, "signal": signal, "linked_minus_single_relative": [round(x, 4) for x in d],
                              "mean": round(float(np.mean(d)), 4), "linked_better": int(np.sum(np.array(d) < 0))}), flush=True)


if __name__ == "__main__":
    main()
