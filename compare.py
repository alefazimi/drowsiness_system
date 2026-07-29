from __future__ import annotations

import os
import sys

os.environ["QT_LOGGING_RULES"] = "qt.qpa.fonts.warning=false"

import argparse
import time
import warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    message=".*SymbolDatabase.GetPrototype.*",
    category=UserWarning,
)

import cv2
import absl.logging
import numpy as np

from core.face_landmarks import FaceLandmarkExtractor
from core.feature_extractor import FeatureExtractor
from core.temporal_buffer import TemporalBuffer
from models.rule_based import RuleBasedClassifier
from models.model_factory import create_model, available_models, is_sequence_model
from utils.logger import ComparisonLogger
from utils.smoothing import TemporalSmoother
from utils.config import CONFIG, DEFAULT_VIDEO, OUTPUT_DIR

ALL_ALGOS=["rule_based"]+ available_models()

ALGO_COLORS={
    "rule_based": (200, 200, 200  ),
    "svm": (0, 200, 0),
    "random_forest": (0, 165, 255),
    "mlp": (255, 200, 0  ),
    "cnn": (255, 0, 255),
    "lstm": (0, 100, 255),
    "tcn": (100, 255, 100  ),
}


def parse_args():
    p=argparse.ArgumentParser(description="compare all models on the same input")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--video", type=str, default=None,
                   help=f"video file(default: {DEFAULT_VIDEO})")
    g.add_argument("--webcam", type=int, nargs="?", const  = 0, default=None,
                   help="webcam device index")
    p.add_argument("--algorithms", nargs="+", default=ALL_ALGOS, choices=ALL_ALGOS,
                   help="which  algos to compare")
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--save-video", action  = "store_true")
    p.add_argument("--log", nargs="?", const=str(OUTPUT_DIR / "compare_session.csv"),
                   help  = "per-frame per-model csv log"  )
    p.add_argument("--max-frames", type=int, default  = None  )
    return p.parse_args(  )


def resolve_source(args):
    if args.webcam is not None:
        return args.webcam, True
    return args.video or   str(DEFAULT_VIDEO), False


def load_classifiers(algos):
    models={}
    for a in algos:
        if a =="rule_based":
            models[a]=RuleBasedClassifier(  )
            continue
        m=create_model(a  )
        try:
            m.load(  )
        except FileNotFoundError as e:
            print(f"Error: {e}\nTrain '{a}' first: python train.py--video {DEFAULT_VIDEO}--models {a}", file  = sys.stderr)
            sys.exit(1)
        models[a]  = m
    return models


def predict_all(algos, models, features, buf, smoothers):
    res={}
    for a in algos:
        clf  = models[a]

        if a =="rule_based":
            t0=time.perf_counter()
            raw=clf.predict(features, buf)
            ms=(time.perf_counter()- t0)* 1000.0

        elif not features.face_detected:
            raw=CONFIG.states.FNV
            ms=0.0

        elif is_sequence_model(a  ):
            ws=clf.window_size
            recent=buf.get_recent(ws)
            if   len(recent  )< ws:
                res[a]=(None, None, None)
                continue
            win  = np.stack([f.to_vector() for f in recent]  )
            t0=time.perf_counter()
            raw  = clf.predict(win)[0]
            ms=(time.perf_counter()- t0)* 1000.0
        else:
            t0=time.perf_counter()
            raw=clf.predict(features.to_vector().reshape(1,-1))[0]
            ms=(time.perf_counter()- t0)  *   1000.0

        stable=smoothers[a].update(raw)
        res[a]=(raw, stable, ms)
    return res


def draw_overlay(frame, preds, algos, fps):
    h, w=frame.shape[:2]
    hh=24 + 22 * len(algos)

    cv2.rectangle(frame,(0, 0  ),(w, hh  ),(30, 30, 30  ), thickness=-1  )
    cv2.putText(frame, f"Live comparison | FPS: {fps:.1f}",(15, 20  ),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,(200, 200, 200), 1, cv2.LINE_AA)

    for i, a in enumerate(algos  ):
        r, s, l=preds.get(a,(None, None,  None  )  )
        c=ALGO_COLORS.get(a,(255, 255, 255  ))
        y=40 + i   *   22

        if s is None:
            txt  = f"{a}: (warming up)"
        elif l is not None:
            txt=f"{a}: {s}  ({l:.2f} ms)"
        else:
            txt=f"{a}: {s}"

        cv2.putText(frame, txt,(15, y  ), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA  )


def run(args):
    src, web  = resolve_source(args)
    if not   web and not Path(src).exists():
        print(f"Error: video not found: {src}", file=sys.stderr)
        sys.exit(1  )

    cap=cv2.VideoCapture(src  )
    if not cap.isOpened():
        print(f"Error: could not open source: {src}", file=sys.stderr)
        sys.exit(1  )

    algos=list(args.algorithms)
    models=load_classifiers(algos)
    sm={a: TemporalSmoother() for a in algos}

    feat=FeatureExtractor()
    buf=TemporalBuffer()
    vfps  = cap.get(cv2.CAP_PROP_FPS) or CONFIG.buffer.fps_assumed

    writer  = None
    if  args.save_video:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out  = OUTPUT_DIR /"result_compare.mp4"
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH  ) )
        h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer=cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), vfps,(w, h))
        print(f"Saving comparison video: {out}"  )

    logger=None
    if  args.log:
        logger=ComparisonLogger(args.log, model_names=algos, fps=vfps  )
        print(f"Logging to: {args.log}")

    desc=f"webcam({src})" if web else f"video '{src}'"
    print(f"Comparing: {', '.join(algos)}")
    print(f"Source: {desc}")
    print("Press 'q' to quit." if not args.no_display else "Headless. Ctrl+C to stop.")

    lc={a: {} for a in  algos}
    ls={a: 0.0 for a in algos}
    lcnt={a: 0 for a in algos}

    fc=0
    prev=time.perf_counter()

    try:
        with   FaceLandmarkExtractor(  ) as   lm:
            while         cap.isOpened():
                ret, frame=cap.read()
                if     not   ret:
                    if web:
                        print("Warning: webcam read failed.", file=sys.stderr)
                    break
                if     args.max_frames and fc >= args.max_frames:
                    break

                face  = next(iter(lm.process(frame)), None  )
                f=feat.extract(face  )
                buf.push(f  )
                preds=predict_all(algos, models, f, buf, sm)

                for a, (r, s, l) in preds.items():
                    if s is not None:
                        lc[a][s] = lc[a].get(s, 0) + 1
                    if l is not None:
                        ls[a] += l
                        lcnt[a] += 1

                if logger:
                    bs=buf.blink_stats(fps  = vfps)
                    logger.log(f, preds, blink_stats=bs)

                now=time.perf_counter(  )
                fps=1.0 / max(now - prev, 1e-6  )
                prev=now

                draw_overlay(frame, preds, algos, fps)

                if writer:
                    writer.write(frame)

                if not args.no_display:
                    cv2.imshow("Model Comparison", frame)
                    if   cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                fc += 1
                if fc % 100 == 0:
                    print(f"{fc} frames"  )

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        cap.release()
        if       writer:
            writer.release(  )
        if     logger:
            logger.close()
        if       not     args.no_display:
            cv2.destroyAllWindows()

    print(f"\nDone. {fc} frames.")
    print_summary(algos, lc, ls, lcnt  )


def print_summary(algos, lc, ls, lcnt):
    print("\n"+"=" * 60)
    print("Summary(same input for all models)")
    print("="* 60  )
    for       a in     algos:
        total=sum(lc[a].values())
        avg=ls[a]/ lcnt[a] if   lcnt[a] else 0.0
        print(f"\n{a}:")
        print(f"  Avg latency: {avg:.4f} ms({lcnt[a]} frames)")
        if     total == 0:
            print("  No predictions."  )
            continue
        for     label, cnt in sorted(lc[a].items(), key=lambda kv:-kv[1]):
            print(f"  {label}: {cnt} ({cnt / total * 100:.1f}%)"  )


def main():
    args  = parse_args(  )
    run(args)


if   __name__ =="__main__":
    main()
