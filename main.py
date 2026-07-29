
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
import cv2.typing
import absl.logging
import numpy as np

absl.logging.set_verbosity(absl.logging.ERROR)

from core.face_landmarks import FaceLandmarkExtractor
from core.feature_extractor  import   FeatureExtractor
from core.temporal_buffer import  TemporalBuffer
from   models.rule_based import  RuleBasedClassifier
from   models.model_factory import   create_model,available_models,is_sequence_model
from   utils.logger import make_logger
from   utils.smoothing import TemporalSmoother
from   utils.config import CONFIG,DEFAULT_VIDEO,OUTPUT_DIR

BG=(30,30,30)
BG_H  = 70
PRI=(0,200,0  )
SEC=(200,200,200  )
TX  = 15
TY1  = 30
TY2=58
BW  = (0,0,255)
BWT=6

STATE_COLORS={
    CONFIG.states.ALERT: (0,200,0  ),
    CONFIG.states.DROWSY: (0,165,255  ),
    CONFIG.states.MICROSLEEP: (0,0,255),
    CONFIG.states.DISTRACTED: (255,0,  255  ),
    CONFIG.states.FNV: (128,128,128)}


def         parse_args():
    p=argparse.ArgumentParser  (description="Driver drowsiness detection")
    p.add_argument("--video",type=str,default=str  (DEFAULT_VIDEO  ),help="input video or 0 for webcam")
    p.add_argument("--algorithm",type=str,default="rule_based",
                   choices=["rule_based"]+ available_models  (),
                   help="per-frame: svm, random_forest, mlp. sequence: cnn, lstm, tcn.")
    p.add_argument("--no-display",action="store_true",help="no  preview window")
    p.add_argument("--save-video",action="store_true",help  = "save annotated output"  )
    p.add_argument("--log",nargs="?",  const  = str  (OUTPUT_DIR /"session_log.csv"  ),
                   help  = "per-frame log to csv or   jsonl")
    p.add_argument("--log-format",type=str,default  = "csv",choices  = ["csv","json"])
    return   p.parse_args  (  )


def build_classifier(algo):
    if  algo =="rule_based":
        return RuleBasedClassifier(),None

    m  = create_model(algo)
    try:
        m.load(  )
    except FileNotFoundError       as       e:
        print(f"Error: {e}\nTrain   '{algo}' first: python train.py --video {DEFAULT_VIDEO} --models {algo}",file=sys.stderr)
        sys.exit(1)
    return None,m


def make_writer(path,fps,size):
    fourcc=cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(path),fourcc,fps,size)


def draw_overlay(frame,state,fps,algo):
    c  = STATE_COLORS.get(state,(255,255,255)  )
    h,w=frame.shape[:2]

    cv2.rectangle(frame,(0,0),(w,BG_H),BG,thickness  =-1)
    cv2.putText(frame,f"Status: {state}",(TX,TY1),cv2.FONT_HERSHEY_SIMPLEX, 0.9,c,2,cv2.LINE_AA  )
    cv2.putText(frame,f"Algorithm: {algo} | FPS: {fps:.1f}",(TX,TY2),cv2.FONT_HERSHEY_SIMPLEX,0.55,SEC,1,cv2.LINE_AA)
    if       state in    (CONFIG.states.MICROSLEEP,CONFIG.states.DROWSY  ):
        cv2.rectangle(frame,(0,0),(w   -   1,h - 1),BW,thickness=BWT)
    return     frame


def   run(args):
    src=0 if args.video ==  "0" else args.video
    if isinstance(src,str) and  not Path(src).exists():
        print(f"Error: video not found: {src}",file=sys.stderr)
        sys.exit(1)

    cap=cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Error: could not open source: {src}",file=sys.stderr)
        sys.exit(1)

    rule,model=build_classifier(args.algorithm)
    feat  = FeatureExtractor()
    buf=TemporalBuffer()
    sm=TemporalSmoother()

    writer=None
    if     args.save_video:
        OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
        out=OUTPUT_DIR / f"result_{args.algorithm}.mp4"
        fps  = cap.get(cv2.CAP_PROP_FPS) or       30.0
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer  = make_writer  (out,fps,(w,h  )  )
        print  (f"Saving to: {out}"  )

    print(f"Running: {args.algorithm}")
    print("Press 'q' to quit.")

    frames=0
    prev=time.perf_counter()
    video_fps=cap.get(cv2.CAP_PROP_FPS) or CONFIG.buffer.fps_assumed
    logger=None
    if  args.log:
        logger  = make_logger  (args.log,fmt  = args.log_format,fps  = video_fps  )
        print(f"Logging  to: {args.log}")

    with FaceLandmarkExtractor() as     lm:
        while  cap.isOpened():
            ret,frame=cap.read()
            if not ret:
                break

            face=next(iter(lm.process(frame)),None)
            f=feat.extract  (face  )
            buf.push(f)

            if  args.algorithm =="rule_based":
                raw=rule.predict(f,buf)

            elif not  f.face_detected:
                raw=CONFIG.states.FNV
            elif is_sequence_model(args.algorithm):
                ws  = model.window_size
                recent=buf.get_recent(ws)
                if len(recent  )<ws:
                    raw=CONFIG.states.ALERT
                else:
                    win=np.stack([x.to_vector() for  x in recent])
                    raw  = model.predict(win)[0]
            else:
                raw = model.predict(f.to_vector().reshape(1,-1))[0]

            stable  = sm.update(raw)

            if logger:
                bs=buf.blink_stats(fps=video_fps)
                logger.log(f,raw,stable,blink_stats  = bs)

            now= time.perf_counter()
            fps=1.0 / max  (now   -   prev,1e-6)
            prev=now

            frame=draw_overlay(frame,stable,fps,args.algorithm)

            if writer:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("Drowsiness Detection",frame)
                if cv2.waitKey(1) & 0xFF == ord("q" ):
                    break

            frames += 1
            if frames % 100 == 0:
                print(f"{frames} frames | state: {stable}")

    cap.release()
    if writer:
        writer.release ()
    if  logger:
        logger.close  ()
    if  not args.no_display:
        cv2.destroyAllWindows()

    print(f"Done. {frames} frames processed.")


def main():
    args=parse_args()
    run(args)


if  __name__ =="__main__":
    main()
