# Handoff: (56) training, Kevin's cheese-drawer retrieval line (2026-12-10)

Continue the next_hidden experiments in `/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden` on branch `next-hidden-microwave`. Reply to Kevin in simple Japanese.

## Standing rules

**Before you run anything**
- Preregister before running. RESULTS_main.md and PREREG_main.md are append-only.
- Never change conditions after you have seen results unless Kevin approves.
- Training needs Kevin's approval. He has approved (56).
- Running downloaded external code needs approval.
- Confirm with Kevin before any destructive or outward-facing action.

**Data**
- Main-line eval data never goes on these servers. That covers sealed LIBERO-Occ, standard LIBERO eval, and the SafeLIBERO eval init states. Do not copy SafeLIBERO init states off adam.
- Never use `eval_states.npz` for dev or smoke runs.
- Official eval runs once only, on dlsta, after the method is frozen.
- Eval seeds must avoid 8000–9699, 11000–11999 and 14000–15999.

**GPUs and machines**
- One GPU per process, with JAX PREALLOCATE=false.
- Never put Qwen/Molmo and π0.5 on the same GPU.
- dlsta: use GPU 0 only. GPUs 1–4 belong to other people.
- adam: use GPU 2 for π0.5. GPU 0 is approved for Qwen.
- Hinton is CPU only.
- If GPU, host memory or disk is above 95%, start nothing new.
- If something crashes, stop until you know the cause.

**Processes and files**
- Don't touch other people's jobs.
- Kill by PID, never `pkill -f`.
- Never edit a running script in place.
- Wait on done files, not `pgrep -f`. A `.done` file only means exit 0.
- Use until-loops or run_in_background, not foreground sleep chains.
- Deletion is allowed only under `~/slocal1`, and you must show the list first.
- Don't modify `.venv_qwen37`.
- Leave `results/logs/occ44main_*` and the (44) result files untouched.

**Analysis**
- Don't analyse until all runs are done.
- Use the prereg-analyst first, then the result-verifier, before you report.
- Read figures and tables in research.
- No further rewind-expert fix/confirm cycles without approval.

**Commits**
- Commit with `git -c user.name=21Kevin22 -c user.email=106457810+21Kevin22@users.noreply.github.com commit`.
- Add no Claude co-author trailer.
- Kevin pushes himself. Remind him to run `git push origin next-hidden-microwave:main`.

**Prereg numbers**
- (54) belongs to another session. (55), (56) and (57) are used here. The next free number is (58).

## Where things stand

| Item | Status | Where |
|---|---|---|
| (53) stage 2 | QWEN 14/20 vs BLIND 8/20, exact p = 0.070, not significant | RESULTS_main.md |
| (55) stage 0 | H-GT 13/20 (top 10/10, middle 3/10); H-NONE 0/20. The gate (≥ 14) was missed, so (55) stopped and we moved to (56). Middle failures: the cheese was lifted and carried but not placed. | commit 0375d35 |
| (57) confirmation | ORACLE 53/60 (gate passed); QWEN 36/60 vs BLIND 22/60; QWEN-only 16, BLIND-only 2; mid-p two-sided 0.00073, so the claim holds. Visibility against segmentation truth: sensitivity 0.64, specificity 0.97. Location guess was "middle" 60/60. The verifier recomputed everything and found no errors. Videos are on adam in `next_hidden_p47/main/runs/cheese57/`. | commit 41dccef |
| (56) prereg add. 1 and scripts | Committed | commit 6d0422e |

### (57) for the thesis

What it can claim: outside a frozen π0.5, an "open, check, open the next drawer" module raises retrieval of a hidden object from 22/60 to 36/60.

What it cannot claim:
- full-occlusion handling in general;
- that the location guess helps;
- that π0.5 does the retrieval: grasping and opening the top drawer are privileged scripts.

The setting is one scene and one object, and this is not an official eval.

### (56) now

- **Demos:** top 65 successful, middle 55, in `results/demo56` and `results/demo56b`. They are copied to dlsta under the same path.
- **Split, in seed order:**
  - train: top 997000–997049, and middle successes from 997500 to 997577 (50);
  - held-out 10 (loss only): 997050–997054 and 997579, 997581–997584.
- **Dataset:** `scripts/build_dataset56.py` writes `occvla/cheese56_mix` to dlsta `~/slocal1/lerobot`.
  - It is being built on dlsta CPU right now. Its log is `results/logs/build56.log` and it writes `results/logs/build56.exit` when done.
  - The dry run gave 53,348 demo frames (100 × 4) and 345 LIBERO episodes (53,404 frames).
  - dlsta's root disk is at 92%, so the data and HF caches go under `~/slocal1` (sdb1, 5.2 TB free).
- **Training:**
  - `main/train56.py` reuses `train35.build`. Only the name `pi05_libero_cheese56_lora` and the `checkpoints56/` directory are new.
  - Settings: batch 32, 4,500 steps, seed 42, warmup 450, cosine 5e-5 → 5e-6, saves at 1500, 3000 and 4499.
- **Launcher:** `scripts/train56_run.sh <exp>` on dlsta.
  - It waits for `results/logs/main16.exit` and for GPU 0 to be empty and under 95%, then trains on GPU 0.
  - `STOP_TRAIN56` stops it; `monitor_train56.sh` sets that flag.
  - It writes `results/logs/train56_<exp>.done` only if the final checkpoint exists.
  - **It is NOT launched yet.**

## Next steps

1. Check `build56.exit` = 0 on dlsta. Then check `meta/info.json` (≈ 745 episodes) and `meta/occvla_split.json`.
2. Run the **train-auditor** on the dataset, train56.py and train56_run.sh before launching. It should check data, seed overlap with eval and dev seeds, norm stats, the image flip and the held-out split.
3. If the audit is clean, launch on dlsta, detached:
   ```
   nohup bash ~/slocal1/Hoki/occ_vla/next_hidden/scripts/train56_run.sh main56 > ~/slocal1/Hoki/occ_vla/next_hidden/results/logs/train56_launch.log 2>&1 &
   ```
   - It will wait for main16 on its own.
   - Optionally do a 30-step smoke run first with a different exp name.
4. **Stage 1:** use checkpoint 1500 on dev `cheese53c_dev` (20 states). Continue if ≥ 1/20; stop and ask Kevin if 0/20. Don't re-pick the checkpoint.
   - This needs a FT runner: start pose from (55)'s H-GT approach, then the trained π0.5 with the location prompt.
   - Serve the checkpoint like `main/serve35.py --ckpt`.
5. **Stage 2:** build 40 new states (996_xxx, same recipe as (53) add. 3). Run FT vs BASE on the final checkpoint, compared with exact two-sided McNemar.
6. **Other pending work:**
   - main16 on dlsta: once it is done, run the prereg-analyst, then verify the /code-review findings (especially #4, pos_noise in condition 9).
   - Draft (49) physparam is still waiting for Kevin's approval.
   - Check the original texts of Hosmer–Lemeshow and ICH E9 before citing them in the thesis.
7. Remind Kevin to push. The latest commit is 6d0422e.

## Key files

- `PREREG_main.md`: sections (53)–(57) and (56) add. 1.
- `RESULTS_main.md`.
- `main/run_cheese53.py`, `main/run_cheese55.py`, `main/run_cheese57.py`, `main/collect56.py`, `main/hidden_initstates.py`, `main/cheese53_states.py`.
- States: `main/init_states_hidden/{cheese53c_dev,cheese56_train,cheese56_train_b,cheese57}.npz`.
- adam working directory: `/home/ubuntu/slocal1/Hoki/occ_vla/next_hidden_p47`. Launch scripts are in `results/logs/run5*.sh`.
