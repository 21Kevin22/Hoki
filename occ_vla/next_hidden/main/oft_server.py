"""PREREG (22): OpenVLA-OFT (moojink libero-10, bf16, L1 head) served with the openpi websocket protocol, so
run_closed_loop.py can use it unchanged. Pre/post-processing follows openvla-oft's experiments/robot/libero/run_libero_eval.py:
256 px flipped images (sent by the client as raw/agentview, raw/wrist when OFT_RAW=1) -> resize_image_for_policy(224),
8-d state, center crop, 2 images; actions: normalize_gripper_action(binarize) + invert_gripper_action; 8 actions per call.
Run with .venv_oft + openpi_client_site on PYTHONPATH:  python main/oft_server.py --port 8000"""
import argparse, asyncio, glob, logging, os, sys, time, traceback
import numpy as np
OFT = "/home/ubuntu/slocal1/third_party/openvla-oft"
sys.path.insert(0, OFT)
from experiments.robot.libero.run_libero_eval import GenerateConfig, initialize_model, process_action
from experiments.robot.openvla_utils import resize_image_for_policy
from experiments.robot.robot_utils import get_action
from openpi_client import msgpack_numpy
import websockets.asyncio.server as _server
import websockets, websockets.frames


class OFTPolicy:
    def __init__(self):
        snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--moojink--openvla-7b-oft-finetuned-libero-10/snapshots/*"))
        assert len(snap) == 1, snap                      # local snapshot directory (openvla-oft requires a directory)
        self.cfg = GenerateConfig(pretrained_checkpoint=snap[0], use_l1_regression=True,
                                  use_diffusion=False, use_film=False, num_images_in_input=2, use_proprio=True,
                                  center_crop=True, num_open_loop_steps=8, unnorm_key="libero_10_no_noops",
                                  task_suite_name="libero_10")
        self.model, self.head, self.proprio, self.noisy, self.proc = initialize_model(self.cfg)

    def infer(self, obs):
        o = {"full_image": resize_image_for_policy(np.asarray(obs["raw/agentview"]), 224),
             "wrist_image": resize_image_for_policy(np.asarray(obs["raw/wrist"]), 224),
             "state": np.asarray(obs["observation/state"], np.float64)}
        acts = get_action(self.cfg, self.model, o, obs["prompt"], processor=self.proc, action_head=self.head,
                          proprio_projector=self.proprio, noisy_action_projector=self.noisy, use_film=False)
        acts = np.stack([process_action(np.asarray(a, np.float64), "openvla") for a in acts])
        return {"actions": acts}


async def main(port):
    pol = OFTPolicy()
    packer = msgpack_numpy.Packer()

    async def handler(ws):
        await ws.send(packer.pack({}))
        while True:
            try:
                obs = msgpack_numpy.unpackb(await ws.recv())
                t0 = time.monotonic(); out = pol.infer(obs)
                out["server_timing"] = {"infer_ms": (time.monotonic() - t0) * 1000}
                await ws.send(packer.pack(out))
            except websockets.ConnectionClosed:
                break
            except Exception:
                await ws.send(traceback.format_exc())
                await ws.close(code=websockets.frames.CloseCode.INTERNAL_ERROR, reason="Internal server error.")
                raise

    async with _server.serve(handler, "0.0.0.0", port, compression=None, max_size=None) as server:
        logging.info("server listening on 0.0.0.0:%d (OFT libero-10)", port)
        await server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8000)
    asyncio.run(main(ap.parse_args().port))
