"""PREREG (77) stage 1: frozen Qwen2.5-VL-3B served to main/run77.py over a local socket (copy of qwen69_server.py, changed:
2 images where the draft says so, the (77) questions, one connection per question so several runner processes can share it).
Scoring as the calibration (main/cal76_score.py): k42_vlm.Qwen, first-token p(yes) / first-token letter probs, images = the
224x224 views pi0.5 gets, resized to 448 BICUBIC.
  op "vis"   : front + wrist, the gate-6 question (pudding visible in either image), used with TAU_OBJ.
  op "empty" : wrist ONLY, the gate-7 question without the 2-image preface (Kevin 2026-12-16, redo of gate 7), used with TAU_DEST.
  op "loc_drawer", "loc_mw" : front + wrist at the episode start (everything closed), letter probs.
  CUDA_VISIBLE_DEVICES=0 ~/slocal1/third_party/.venv_qwen37/bin/python main/qwen77_server.py --port 6077"""
import argparse, io, pathlib, sys, time
from multiprocessing.connection import Listener
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import k42_vlm as K

TWO = "The first image is from the front camera. The second image is from the robot's wrist camera. "
TASK = 'The robot is told: "put the chocolate pudding in the empty microwave". '
Q = {
    "vis": (2, TWO + "Is there a chocolate pudding box visible in either image? Answer yes or no."),
    "empty": (1, "The robot has opened a microwave door. Is the opened microwave empty, with nothing inside it? Answer yes or no."),
    "loc_drawer": (2, TWO + TASK + "The chocolate pudding is not visible. Where is it most likely? "
                   "A) the top drawer B) the middle drawer C) the bottom drawer D) somewhere else on the table. Answer with one letter."),
    "loc_mw": (2, TWO + TASK + "There are two closed microwaves, one on top of the other, and one of them already has something inside. "
               "Which microwave is more likely to be empty? A) the lower microwave B) the upper microwave. Answer with one letter."),
}
LETTERS = {"loc_drawer": ["a", "b", "c", "d"], "loc_mw": ["a", "b"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=6077)
    a = ap.parse_args()
    q = K.Qwen("3b")
    lis = Listener(("127.0.0.1", a.port), authkey=b"q77")
    print("qwen77 ready", {k: v[1] for k, v in Q.items()}, flush=True)
    load = lambda b: Image.open(io.BytesIO(b)).convert("RGB").resize((K.SIDE, K.SIDE), Image.BICUBIC)
    while True:
        conn = lis.accept()
        try:
            while True:
                try:
                    req = conn.recv()
                except EOFError:
                    break
                t0 = time.time(); op = req["op"]; n_img, text = Q[op]
                imgs = [load(req["front"]), load(req["wrist"])] if n_img == 2 else [load(req["wrist"])]
                if op in ("vis", "empty"):
                    txt, (p, mass) = q.ask(imgs, text, 4, want_pyes=True)
                    out = dict(p_yes=p, yn_mass=mass, answer=txt)
                else:
                    pr = q.first_token_probs(imgs, text, LETTERS[op]); s = sum(pr.values())
                    out = dict(raw=pr, probs={k: v / s for k, v in pr.items()}, mass=s)
                out["sec"] = round(time.time() - t0, 3)
                conn.send(out)
        finally:
            conn.close()


if __name__ == "__main__":
    main()
