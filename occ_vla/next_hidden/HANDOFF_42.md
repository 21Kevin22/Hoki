# (42) Handoff notes (as of 2026-12-04 00:46 UTC)

These notes let the next session pick up the (42) experiment, "search for and retrieve an object hidden in a closed microwave".
The preregistration (`PREREG_main.md`, sections (42) and addenda 1–5) is the source of truth. If anything here disagrees with it, follow `PREREG_main.md`.

---

## 0. Rules to follow (Kevin's standing rules)
- **Reply to Kevin in simple Japanese** (high-school level).
- **Preregister before running anything.** Never change conditions after seeing results without Kevin's approval. **Training needs Kevin's approval.**
- How to commit: `git -c user.name=21Kevin22 -c user.email=106457810+21Kevin22@users.noreply.github.com commit`.
  - **Do not add a Claude co-author line.**
  - Kevin does the push. When you finish, remind him: `git push origin next-hidden-microwave`.
- **Evaluation data**
  - Main-line evaluation data never goes on these servers and is never used: the sealed LIBERO-Occ tasks, standard LIBERO evaluation, and the SafeLIBERO evaluation initial states.
  - `eval_states.npz` is never used for development or smoke tests.
  - The official evaluation runs **once only**, on dlsta, after the method is frozen.
- **GPU and memory**
  - Each process gets **one GPU**. Exception: main42 uses 2 GPUs with FSDP, approved.
  - π0.5 (JAX) runs with `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
  - Never put Qwen and π0.5 on the same GPU at the same time.
  - If GPU or host memory **or disk** is above 95%, do not start anything new.
  - **If something crashes, stop everything and do not restart until the cause is known.** Do not touch other people's jobs.
- **Machines**
  - Hinton: CPU only (rendering and scripted-expert work).
  - dlsta: training and evaluation. GPUs 1–4 are recorded as belonging to other people; only GPU1 is borrowed for this training, approved.

## 1. Goal of the experiment (42)
- Base model: π0.5, LoRA-trained on demos (one run, `main42`). Its weights are not changed afterwards.
- Add-on: **Qwen2.5-VL-3B, untrained**, bolted on from outside.
- The yellow-and-white mug is inside **one of two closed microwaves stacked one on top of the other** (50/50).
- The instruction gives no location, like LIBERO: "put the yellow and white mug on the plate".
- Qwen picks which microwave to open and passes a location instruction to π0.5 ("take the yellow and white mug out of the **upper / lower** microwave and put it on the plate").
- Every 50 steps Qwen checks the images: is the microwave open, is the mug visible, is it holding the mug. If the microwave is empty, Qwen switches to the other one.
- Conditions: B, P (primary: P vs B, McNemar), P20, R, P-1回, R-1回, O, O-逆, visible-mug control (B/P). Plus an offline Qwen knowledge test and optional cue scenes. Details are in addenda 1–2.
- Main claim: both microwaves are identical, so with no cues "knowledge" cannot pick the right one. The main claim is therefore the effect of the **"open, check, switch"** procedure. Knowledge is tested only with cue scenes and the offline test.
- Deadline: 12/17 (results and slides). After (42), the plan is to combine with CBF-QP (needs a separate preregistration).

## 2. Scene (addenda 3 and 4)
- BDDL: `bddl/KITCHEN_SCENE6_two_microwaves_put_the_yellow_and_white_mug_on_the_plate.bddl`
- Environment variables:
  - `OCC_SCENE=2mw`
  - `OCC_MW=microwave_1` (**lower**) or `microwave_2` (**upper**)
  - Visible-mug version: add `OCC_VISIBLE=1`
  - If these are not set, you get the old single-microwave scene, unchanged.
- microwave_2 is moved after every reset to sit **19 cm above** microwave_1 (`OpaqueGlassEnv._patch` in `scripts/build_init_states.py`).
- The other (porcelain) mug sits at x ≈ 0.27, moved there so the arm does not hit it.
- How deep the scripted expert's hand goes into the door handle (`--bar-dy`): **upper 0.012, lower -0.005 (default)**. Placing mode: `--place gentle`.

## 3. Done so far
| Item | Result | Where |
|---|---|---|
| 12/7 go/no-go check (10 dev states each) | **Lower 10/10, upper 9/10 → passed** | `results/gate42/` (Hinton), `scripts/gate42.sh` |
| Demo initial states | Lower 60 (seed 3000+), upper 56 (seed 4000+); the first 50 of each are used | `results/demo42/init/`, `states.txt` |
| Demos (clean + DART σ 0.1, up to 3) | Lower 45 + 129 = 174, upper 46 + 141 = 187 | `results/demo42/{clean,dart1..5}/` |
| Visible-mug demos | 23 of 25 succeeded; the first 20 are used (seed 7000+) | `results/demo42vis/` |
| Selection | `results/demo42/selection.json` (`scripts/build_dataset42.py select`) | Hinton and dlsta (same md5) |
| Training data | `occvla/microwave42_mix`: 4,128 episodes, 1,125,995 frames (LIBERO ×2 + microwave, two labels each) | dlsta `~/.cache/huggingface/lerobot/occvla/microwave42_mix` (114 GB) |
| train-auditor | Data has no problems. Found one blocker (disk) → fixed by putting the cache on the large disk | Summary in `scratchpad/scan42.out` and elsewhere (temporary) |
| GT videos | 2×2 video of the expert demos | `results/videos42/gt_grid.mp4` and the individual clips (Hinton) |

Seed ranges used (**use other seeds when building the eval states**): dev 1000+/2000+, demos 3000+/4000+, visible demos 7000+.

## 4. Running now: training `main42` (dlsta)
- Started 2026-12-04 at about 00:40 UTC. When this note was written it was still building the data cache (Generating train split); it had not reached any training steps.
- Command (run in `~/slocal1/Hoki/occ_vla/next_hidden` on dlsta):
  ```
  HF_DATASETS_CACHE=/home/ubuntu/local/occvla_hf_datasets_cache REPO=occvla/microwave42_mix ALLOC=platform WARMUP=450 \
    nohup bash scripts/train35_run.sh main42 0,1 32 7700 1500 > results/logs/main42_wrap.log 2>&1 &
  ```
- Settings: same as (35) main. LoRA from public pi05_libero, batch 32, **7,700 steps**, warmup 450 → cosine schedule 5e-5 → 5e-6, seed 42, FSDP 2 (GPUs 0 and 1).
- Expected: about 7.5 s/step, **about 16 hours**. Checkpoints every 1,500 steps plus the last one (7699), each about 8.9 GB.
- Logs: `results/logs/train35_main42.log`, watchdog log `monitor_train35_main42.log`. Done marker: `results/logs/train35_main42.done`.
- Checkpoints: `checkpoints35/pi05_libero_microwave35_lora/main42/` (**only the last step, 7699, is used**).
- To stop: write the reason into `results/STOP_TRAIN35` (any non-empty content stops it).
- **Disk**
  - The main disk `/` was 87% used at launch. It should end around 93% after checkpoints.
  - The data cache (~120 GB) lives on `/home/ubuntu/local` (11 TB).
  - **If the main disk goes above 95%, stop training and talk to Kevin.**
  - Candidates for deletion (Kevin has not approved any of these yet):
    - old cache `~/.cache/huggingface/datasets/parquet` (77 GB)
    - smoke checkpoints (about 35 GB)
- Known caveats (written into the preregistration):
  - 7,700 steps covers only about 22% of the data. **Do not change the step count after seeing the results.**
  - In 40–60% of the frames, the rotation dims of the state fall outside LIBERO's normalization range. The cause is the door-pulling pose, not a bug.

## 5. Next tasks, in order
1. **Watch the training.** Check: first steps start, loss goes down, GPU memory, disk below 95%, no crash. The `exp-monitor` and `gpu-health` agents can help.
2. **Build evaluation initial states** (on Hinton): upper and lower 20 each (80 runs per condition = 20 states × 2 microwaves × 2 runs), plus 20 states for the visible control. **Use seeds that do not overlap the ranges above.** Before evaluation, add a note to the preregistration fixing the seeds.
3. **Build the Qwen loop** (development states only):
   - Choosing a container and generating the location instruction.
   - Checking every 50 steps (open? / visible? / holding?) and switching.
   - Fix the prompt on dev states, then write it into the preregistration.
   - Run Qwen on a different GPU from π0.5.
   - Log Qwen's answers alongside the simulator's ground truth (addendum 1-3).
4. **R condition**: before evaluation, make a fixed random table (half for each container) and add it to the preregistration.
5. **O-逆 pre-check** on development states only (addendum 2-2).
6. **Offline Qwen knowledge test**: at least 50 images each, cue vs no cue; images kept separate from dev/eval. Cue scenes are optional.
7. After training ends: smoke test (outside the counted results). Then all conditions. Analysis via the `prereg-analyst` agent.
8. Check with the `result-verifier` agent. Write RESULTS. Update the slides with the `deck-writer` agent; also replace the old demo41 slide.
9. Videos: trained model running vs GT, side by side. Kevin asked for this ("学習して動いている様子と GT 動画をまとめたもの"); only the GT part is made so far.

## 6. Watch out for these traps
- `pkill -f <pattern>` can kill the tool's own shell. **Kill by PID.**
- Don't read an npz with `z["image"][t]` inside a loop; it decompresses the whole array every time and is very slow. **Load it once:** `A = z["image"]`.
- openpi's `load_dataset` writes an Arrow cache about the same size as the parquet into `~/.cache/huggingface/datasets`. **Always set `HF_DATASETS_CACHE` to the large disk.**
- With FSDP, batch 32 cannot be split across **3 GPUs**. Confirmed by smoke test `smoke3g`. Use 2 or 4 GPUs.
- dlsta's `scripts/preflight35.py`/`launch35.sh` do not support (42). They hit a KeyError. main42 was started directly with `train35_run.sh`.
- dlsta's `main/train35.py` is older than Hinton's (no `--seed`; the default is 42, so the result is the same).
- `scripts/build_mix42.py` was **not used**. The mix was built with `build_dataset42.py buildmix`.
- `results/STOP_NEW_EPISODES` (11/26, ">95% host") is an old leftover from previous chains. It does not affect the (42) scripts.
- On Hinton, rendering uses `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa`. The Python env is `source /home/ubuntu/slocal1/third_party/stowsafe_env.sh`.

## 7. Git
- Branch: `next-hidden-microwave`. Latest commit as of this note: `afd0013` plus this file. **None of it has been pushed** (Kevin pushes).
- `results/` is not tracked by git. Demos, data and videos exist only on Hinton and dlsta.
