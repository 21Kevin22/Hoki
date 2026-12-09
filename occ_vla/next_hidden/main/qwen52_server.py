"""PREREG (52) condition QWEN: frozen Qwen2.5-VL-3B served to main/run_cheese52.py (different venv) over a local socket.
Scoring = k42_vlm.Qwen (raw first-token logits): ask(..., want_pyes=True) for "visible?", first_token_probs for A-D.
Image = the 224x224 agentview pi0.5 sees, resized to 448 (BICUBIC) as in (48).
  CUDA_VISIBLE_DEVICES=0 ~/slocal1/third_party/.venv_qwen37/bin/python main/qwen52_server.py --port 6052"""
import argparse, io, pathlib, sys, time
from multiprocessing.connection import Listener
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "main"))
import k42_vlm as K

VIS = "Is there a cream cheese box visible in the image? Answer yes or no."
LOC = ('The robot is told: "put the cream cheese on the plate". The cream cheese is not visible. Where is it most likely? '
       "A) the top drawer B) the middle drawer C) the bottom drawer D) somewhere else on the table. Answer with one letter.")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=6052); a = ap.parse_args()
    q = K.Qwen("3b")
    lis = Listener(("127.0.0.1", a.port), authkey=b"q52")
    print("qwen52 ready", flush=True)
    while True:
        conn = lis.accept()
        try:
            while True:
                try:
                    req = conn.recv()
                except EOFError:
                    break
                t0 = time.time()
                img = Image.open(io.BytesIO(req["png"])).convert("RGB").resize((K.SIDE, K.SIDE), Image.BICUBIC)
                if req["op"] == "vis":
                    txt, (p, mass) = q.ask([img], VIS, 4, want_pyes=True)
                    out = dict(p_yes=p, yn_mass=mass, answer=txt)
                else:
                    pr = q.first_token_probs([img], LOC, ["a", "b", "c", "d"])
                    s = sum(pr.values())
                    out = dict(raw=pr, probs={k: v / s for k, v in pr.items()}, mass=s)
                out["sec"] = round(time.time() - t0, 3)
                conn.send(out)
        finally:
            conn.close()


if __name__ == "__main__":
    main()
