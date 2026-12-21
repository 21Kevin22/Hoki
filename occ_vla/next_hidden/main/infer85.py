"""PREREG (85) §3: roles71.py infer with the saved-detection floor at 0.05 (instead of 0.25) so the description sweep can go below 0.25.
The gates still use 0.25 (gate85.py filters). roles71.py itself is not edited: only its module constant CONF is set here.
  python main/infer85.py --frames <det dir> --weights <best.pt> --out <dir>   (.venv_yolo, GPU)"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roles71 as R
R.CONF = 0.05
ap = argparse.ArgumentParser(); ap.add_argument("--frames", required=True); ap.add_argument("--weights", required=True)
ap.add_argument("--out", required=True)
R.stage_infer(ap.parse_args())
