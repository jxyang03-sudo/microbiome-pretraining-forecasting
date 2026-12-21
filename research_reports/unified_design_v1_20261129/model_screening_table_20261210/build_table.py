"""Build the supplementary model-screening table from the original aggregate outputs (read-only).

Inputs are verified against their recorded SHA-256 before use. Every number in the table is read from
these files; nothing is typed by hand.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCREEN = ROOT / "research_reports/patient_level_tests_v1/v1_baselines/summary.json"
PILOT = ROOT / "research_reports/tpatchgnn_pilot_v1/summary.json"
RERUN = ROOT / "benchmarks/wavegnn_nogate_pilot_v1/runs/compare_full_v1/summary.json"
EXPECTED = {
    SCREEN: "97efbd175e3c1ee96d75a5b671a3f4907f8939bdacf3df486bc68eeed987f03c",
    PILOT: "086903043f8a68d9694f278f6a360169c5a44a3cea54d6cbbeff678995ca41d4",
    RERUN: "784230e16034ecdf907f34f76916ff6e67ac8f140f8e0f5261bcab241b44b22c",
}
OUT = Path(__file__).with_name("table_S_model_screening_v9.md")   # v9: one row per architecture, the version closest to the original (WaveGNN without the gates, STraTS and GRU-D with the authors' run settings, ASTGI point graph); note b reworded; note e gives the WaveGNN/t-PatchGNN reason (researcher, 2026-12-10); v8: reruns as notes e (WaveGNN without the gates) and f (STraTS and GRU-D with the authors' run settings), no new rows (researcher, 2026-12-10); v7: M7F row without reason code; adapter wording per review (2026-12-10); v6: M7F listed again as the ASTGI point-graph adaptation (researcher, 2026-12-10); v5: inspired label no longer says "not from the authors' code" (author code was available as a reference; researcher, 2026-12-10); v4: TPG listed like every other row, label note added, mc-prediction relabeled as port (researcher, 2026-12-10); v3: M7F not listed (researcher, 2026-12-10), American spelling; v2: conditions on c/d, note e removed (review)

NAMES = {
    "M1": "Visit-token Transformer",
    "M2": "HyperIMTS (port)",
    "M3": "iTransformer (port)",
    "M4A": "STraTS (port)",
    "M5A": "GRU-D (port)",
    "M6": "PatchTST (port)",
    "M7F": "ASTGI point-graph adaptation",
    "M8G": "WaveGNN-inspired multi-graph adaptation",
    "MicroProphet": "MicroProphet (adapter)",
    "mc-prediction": "mc-prediction (port)",
    "TPG": "t-PatchGNN (port)",
}
STATUS = {"M2": ("Main analyses", ""), "TPG": ("Main analyses", "")}
REASONS = {
    "M1": "a", "M4A": "a", "M5A": "a", "mc-prediction": "a",
    "MicroProphet": "b", "M7F": "b",
    "M3": "d", "M6": "c, d", "M8G": "e",
}
RERUNS = {"M8G": "M8F", "M4A": "M4", "M5A": "M5"}   # version closest to the original -> version it replaces


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row(results, model):
    hits = [r for r in results if r["model"] == model and r["fraction"] == "1.0" and r["B"] == "HistoryMean"]
    if len(hits) != 1:
        raise ValueError(f"{model}: expected one row, found {len(hits)}")
    return hits[0]


def main():
    for path, digest in EXPECTED.items():
        if sha(path) != digest:
            raise ValueError(f"checksum mismatch: {path}")
    screen = json.loads(SCREEN.read_text(encoding="utf-8"))["results"]
    pilot = json.loads(PILOT.read_text(encoding="utf-8"))["results"]

    # The pilot reran the same pipeline; its shared models must reproduce the screening point estimates exactly.
    for m in ("M2", "M4"):
        if row(screen, m)["normalized_mse"] != row(pilot, m)["normalized_mse"]:
            raise ValueError(f"{m}: pilot does not reproduce the screening estimate")

    # Reruns: the shared-setting rows of the rerun summary must equal the screening; reruns are reported as notes.
    rerun = json.loads(RERUN.read_text(encoding="utf-8"))["results"]
    for new, old in RERUNS.items():
        if row(rerun, old)["normalized_mse"] != row(screen, old)["normalized_mse"]:
            raise ValueError(f"{old}: rerun summary does not reproduce the screening estimate")
        if row(rerun, new)["n_patients"] != 108:
            raise ValueError(f"{new}: unexpected patient count")

    source = {m: (rerun if m in RERUNS else pilot if m == "TPG" else screen) for m in NAMES}
    entries = [(m, row(source[m], m), "") for m in NAMES]
    if {r["n_patients"] for _, r, _ in entries} != {108}:
        raise ValueError("unexpected patient count")
    for m, r, _ in entries:                       # notes a and b must follow from the numbers
        lo, hi = (1 + x for x in r["boot95_relative"])
        codes = REASONS.get(m, "")
        if ("a" in codes.split(", ")) != (lo > 1) or ("b" in codes.split(", ")) != (lo <= 1 <= hi):
            raise ValueError(f"{m}: notes a/b do not match the interval")
    entries.sort(key=lambda e: e[1]["normalized_mse"])

    lines = [
        "| Model | Ratio to History Mean (95% CI) | Participants with lower error than History Mean | Status |",
        "|---|---|---|---|",
    ]
    for m, r, mark in entries:
        lo, hi = (1 + x for x in r["boot95_relative"])
        status, _ = STATUS.get(m, ("Not carried forward", ""))
        code = REASONS.get(m, "")
        if code:
            status += f" ({code})"
        lines.append(f"| {NAMES[m]}{mark} | {r['normalized_mse']:.3f} ({lo:.3f}–{hi:.3f}) "
                     f"| {100 * r['share_A_better']:.0f}% | {status} |")

    text = "\n".join([
        "# Supplementary Table S X. Exploratory architecture screening on HMP2",
        "",
        "\n".join(lines),
        "",
        "Ratio: mean per-participant forecast MSE (CLR scale) of the model trained from random initialization with "
        "all training labels, divided by that of History Mean for the same participants; values below 1 indicate "
        "lower error than History Mean. Each of the 108 participants was a test participant once in each of three "
        "repetitions of five-fold cross-validation, and errors were averaged over repetitions before comparison. "
        "Confidence intervals are percentile intervals from 2,000 participant-level bootstrap resamples. "
        "Rows are ordered by the ratio. Hyperparameters were not tuned for each architecture: STraTS and GRU-D used the "
        "hyperparameter values given in the authors' run script, and the other architectures used settings shared across models or "
        "published defaults. The screening used an earlier feature table and split scheme than the main "
        "analyses; architecture settings for the main analyses were specified separately.",
        "",
        "Labels. Port: the architecture was re-implemented in PyTorch from the authors' public source code "
        "(HyperIMTS, PatchTST and t-PatchGNN from the PyOmniTS library; iTransformer and STraTS from the original "
        "repositories; GRU-D from the STraTS repository) and connected to a common input and output interface; "
        "for t-PatchGNN, patches were defined as fixed time windows so that they could hold irregular visits. "
        "mc-prediction is also a port: its official release (v1.1.1) is written in TensorFlow/Keras, and its graph "
        "clustering and per-cluster temporal convolutional networks, including their output layers, were "
        "re-implemented in PyTorch. Adapter: the same Hugging Face Transformers model class (PatchTST) and effective "
        "architecture configuration as the original MicroProphet code were used, changing only the numbers of input "
        "channels, input time steps and output time steps. For mc-prediction and MicroProphet, inputs were averaged into weekly "
        "slots and outputs were linearly interpolated to the forecast times. Inspired or adaptation: written for this "
        "study following the published method, with the authors' public code available as a reference, and adapted "
        "to forecasting, masked reconstruction and the common interface; it is not a port of that code. No label: "
        "designed for this study. All models were trained with the shared training pipeline, not the original "
        "training scripts, and were evaluated with the same splits and metrics.",
        "",
        "a. Higher forecast error than History Mean.",
        "",
        "b. The confidence interval of the ratio includes 1.",
        "",
        "Notes c and d are static readings of the implemented masked-reconstruction path under one condition: a single "
        "input visit at which the target feature is unobserved while other features are observed. They concern whether an "
        "information path exists, not whether a trained model uses it, and do not extend to a feature with observed history.",
        "",
        "c. The reconstruction output for the unobserved feature cannot draw on the other features observed at that visit.",
        "",
        "d. With the same input, query time and shared output head, two or more such unobserved features receive identical "
        "reconstructions.",
        "",
        "e. Shares its overall design with t-PatchGNN: a temporal encoder for the series of each feature followed by "
        "message passing over a learned feature graph. t-PatchGNN, which has fewer parameters, was carried forward.",
        "",
    ])
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(OUT)


if __name__ == "__main__":
    main()
