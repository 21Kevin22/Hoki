"""(44) dev states only: after the 10 wait steps (zero action, gripper open as openpi's LIBERO client), where are the bodies
whose dev placement differs from the official range? Structure only, no policy."""
import os, sys, json
import numpy as np, torch
_tl = torch.load
torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})
sys.path.insert(0, "/home/ubuntu/slocal1/Hoki/occ_vla/scripts")
import register_libero_occ_suites  # noqa
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
ts = benchmark.get_benchmark_dict()["libero_10_occluded"]()
WATCH = {0: ["chefmate_8_frypan_1_main", "basket_1_main"], 1: ["black_book_1_main", "white_storage_box_1_main"],
         4: ["ketchup_1_main", "yellow_book_1_main"], 5: ["ketchup_1_main", "milk_1_main", "orange_juice_1_main"],
         6: ["ketchup_1_main", "milk_1_main", "orange_juice_1_main"], 9: ["wooden_shelf_1_main", "black_book_1_main"]}
for ti, names in WATCH.items():
    task = ts.get_task(ti)
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                             camera_heights=8, camera_widths=8)
    env.seed(7); env.reset()
    sim = env.sim
    for k, st in enumerate(np.load(f"main/occ_states/dev/libero_10_occluded_{ti}.npz")["states"][:2]):
        env.set_init_state(st)
        for _ in range(10):
            env.step([0, 0, 0, 0, 0, 0, -1])
        out = {n: np.round(sim.data.body_xpos[sim.model.body_name2id(n)], 3).tolist() for n in names}
        print(json.dumps(dict(task=ti, dev=k, after_wait=out)), flush=True)
    env.close()
