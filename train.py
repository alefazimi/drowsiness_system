from __future__ import annotations

import os
import sys

os.environ["QT_LOGGING_RULES"] = "qt.qpa.fonts.warning=false"

import argparse
import warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    message=".*SymbolDatabase.GetPrototype.*",
    category=UserWarning,
)

import numpy as np
from sklearn.model_selection import train_test_split

from models.model_factory import create_model, available_models, is_sequence_model
from models.sequence_classifier import SequenceDatasetBuilder
from utils.config import CONFIG, OUTPUT_DIR, DEFAULT_VIDEO
from utils.dataset_builder import VideoDatasetBuilder
from utils.logger import make_logger

def parse_args():
    p=argparse.ArgumentParser(description="train models")
    p.add_argument("--video", type=str, default=str(DEFAULT_VIDEO), help="video path")
    p.add_argument("--max-frames", type=int, default=None, help="limit frames")
    p.add_argument("--models", nargs="+", default=available_models(), choices=available_models(),
                   help="models: svm\
        random_forest, mlp, cnn, lstm, tcn")
    p.add_argument("--log", nargs="?", const=str(OUTPUT_DIR / "dataset_log.csv"), help="save  log")
    p.add_argument("--log-format", type=str, default="csv", choices=["csv", "json"])
    p.add_argument("--window-size", type=int, default=None, help="override sequence window size")
    p.add_argument("--epochs", type=int, default=None, help="override training epochs")
    return p.parse_args()


def build_dataset(video, max_frames, log_path=None, log_format="csv"):
    print("[1/4] extracting features")
    builder = VideoDatasetBuilder(video)
    samples = builder.build(max_frames=max_frames, log_path=log_path, log_format=log_format)

    if not samples:
        print("Error: no frames processed.", file=sys.stderr)
        sys.exit(1)

    X, y, fi = builder.to_arrays_with_index(samples)
    print(f"  {len(y)} samples")

    u, c = np.unique(y, return_counts=True)
    print(" Label distribution:")
    for label, cnt in zip(u, c):
        print(f"  {label}: {cnt} ({cnt / len(y) * 100:.1f}%)")

    if len(u) < 2:
        print("\nNeed at least two classes. Use a video with mixed states or tune thresholds.", file=sys.stderr)
        sys.exit(1)

    dom = np.argmax(c)
    if c[dom] / len(y) > 0.85:
        print(f"\nWarning: '{u[dom]}' is {c[dom] / len(y) * 100:.1f}% of data. Imbalanced.", file=sys.stderr)

    return X, y, fi


def split_per_frame(X, y):
    print("[2/4] splitting(random, per-frame)")
    cfg = CONFIG.ml
    u, c = np.unique(y, return_counts=True)
    strat = y if(len(u) > 1 and np.all(c >= 2)) else None

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=strat)
    print(f"Train: {len(ytr)} | Test: {len(yte)}")
    return Xtr, Xte, ytr, yte


def split_for_sequences(X, y, fi):
    print("[2/4] splitting(time-based, sequences)")
    cfg = CONFIG.ml
    order=np.argsort(fi)
    X, y, fi = X[order], y[order], fi[order]

    cut = int(len(y) * (1 - cfg.test_size))
    Xtr, Xte = X[:cut], X[cut:]
    ytr, yte=y[:cut], y[cut:]
    ftr, fte = fi[:cut], fi[cut:]
    print(f"Train: {len(ytr)} | Test: {len(yte)} (cut at frame {fi[cut] if cut < len(fi) else 'end'})")
    return Xtr, Xte, ytr, yte, ftr, fte


def build_windows(Xtr, ytr, ftr, Xte, yte, fte, ws, stride):
    Xtw, ytw = SequenceDatasetBuilder.build_windows(Xtr, ytr, window_size=ws, stride=stride, frame_indices=ftr)
    Xtew, ytew = SequenceDatasetBuilder.build_windows(Xte, yte, window_size=ws, stride=1, frame_indices=fte)
    return Xtw, ytw, Xtew, ytew


def train_models(names, Xtr, ytr, Xte, yte, Xts, yts, Xte_s, yte_s, ws, epochs):
    print("[3/4] training")
    results = {}

    for name in names:
        print(f"\n    >>> {name}")

        if is_sequence_model(name):
            if Xts is None or len(yts) == 0:
                print(f"        Skipping {name}: not enough frames for window size {ws}.", file=sys.stderr)
                continue

            m = create_model(name, window_size=ws)
            kw = {"epochs": epochs} if epochs else {}
            m.fit(Xts, yts, **kw)
            m.save()
            rep = m.evaluate(Xte_s, yte_s)
        else:
            m = create_model(name)
            m.fit(Xtr, ytr)
            m.save()
            rep = m.evaluate(Xte, yte)

        results[name] = rep
        print(f"  Accuracy: {rep['accuracy']:.4f}")
        print(f"  Latency: {rep['avg_latency_ms']:.4f} ms(+/- {rep['std_latency_ms']:.4f}, {rep['latency_samples_used']} samples)")

    return results


def write_report(results):
    print("[4/4] writing report")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "comparison_report.txt"

    lines = ["Driver State Detection Comparison Report", "=" * 60, ""]
    for rep in results.values():
        lines.append(f"Model: {rep['model_name']}")
        lines.append(f"  Accuracy: {rep['accuracy']:.4f}")
        lines.append(f"  Avg latency: {rep['avg_latency_ms']:.4f} ms")
        lines.append(f"  Std: {rep['std_latency_ms']:.4f} ms")
        lines.append(f"  Samples: {rep['latency_samples_used']}")
        lines.append("  Report:")
        lines.append(rep["classification_report"])
        lines.append(f"  Labels: {rep['confusion_matrix_labels']}")
        lines.append("  Matrix:")
        lines.append(str(rep["confusion_matrix"]))
        lines.append("-"*30)

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"    Saved: {path}")
    return path


def main():
    args = parse_args()
    video = Path(args.video)

    X, y, fi = build_dataset(video, args.max_frames, log_path=args.log, log_format=args.log_format)

    need_seq = any(is_sequence_model(m) for m in args.models)
    need_pf = any(not is_sequence_model(m) for m in args.models)

    Xtr = Xte = ytr = yte = None
    if  need_pf:
        Xtr, Xte, ytr, yte=split_per_frame(X, y)

    Xts = yts = Xte_s = yte_s = None
    ws = args.window_size or CONFIG.sequence.window_size
    if need_seq:
        xs_tr, xs_te, ys_tr, ys_te, fi_tr, fi_te = split_for_sequences(X, y, fi)
        Xts, yts, Xte_s, yte_s = build_windows(xs_tr, ys_tr, fi_tr, xs_te, ys_te, fi_te, ws, CONFIG.sequence.train_stride)
        print(f"  Sequence windows -- train: {len(yts)}, test: {len(yte_s)} (ws={ws})")

    results = train_models(args.models, Xtr, ytr, Xte, yte, Xts, yts, Xte_s, yte_s, ws, args.epochs)
    write_report(results)
    print("\nDone.")


if __name__ == "__main__":
    main()
