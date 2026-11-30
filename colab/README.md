# Training the ice-walking policy on Google Colab

`train_ice_colab.ipynb` trains the G1 walking policy from `train_ice.py` on a Colab GPU instead of
a paid Hugging Face job. Every checkpoint is saved to your Google Drive, so when Colab drops the
session you lose a few minutes, not the run. You do not need to read any code to use it.

## Before you start

- A Google account with **Colab Pro** (the free tier also works, more slowly; see the time estimates).
- About **200 MB free on Google Drive**. A full run writes roughly 50-100 MB.
- A computer that can stay awake with the browser tab open for a few hours. Turn off sleep.

## Steps

1. Open the notebook in Colab: **File > Upload notebook** and pick `colab/train_ice_colab.ipynb`
   (or open it from GitHub inside Colab with **File > Open notebook > GitHub**).
2. **Runtime > Change runtime type.** Under *Hardware accelerator* pick a GPU, then **Save**:
   - **L4**: the recommended choice on Colab Pro. Its 24 GB of GPU memory should hold the 8,192
     parallel robots the repo's own runs used (they ran on a bigger GPU; step 3 stops and tells you
     what to change if it does not fit), and it uses compute units more slowly than an A100.
   - **A100**: faster, if Colab offers it, but it uses your compute units faster. Worth it only if
     the L4 estimate from step 3 is longer than you want to wait.
   - **T4**: the free-tier GPU. It works, at half the robots (4,096), and takes several times
     longer. Use it if you are out of compute units.
   - Leave *High-RAM* off; it is not needed.
3. **Runtime > Run all.** A Google pop-up asks for access to your Drive: allow it. That is the only
   thing you have to click.
4. **Keep the tab open** until the training step finishes. Colab Pro (unlike Pro+) has no
   background execution: if you close the tab or the computer sleeps, the session ends soon after.
   Colab may also show an "Are you still there?" box now and then; click it.

### Compute units (Colab Pro)

Colab Pro gives you a monthly allowance of compute units, and a bigger GPU uses them faster. The
rates change, so this README does not quote them. To see yours: with the GPU runtime connected,
open **Runtime > View resources** (or click the RAM/Disk meter at the top right). Colab shows the
usage rate of the current runtime and your remaining balance there. If you type that rate into
`UNITS_PER_HOUR` in the SETTINGS cell, step 3 prints how many units the whole run should take.
If the balance runs out mid-run, Colab disconnects; the checkpoints on Drive are safe and the
run can be finished later or on a free T4.

## What you will see

| Step | What happens | How long |
|---|---|---|
| SETTINGS | Prints the run name, recipe and number of steps. | instant |
| 1. Setup | Shows the GPU you got, how many robots it will simulate and the time budget per session. Installs a pinned Python environment, mounts Drive, downloads the code, runs the repo's own smoke test. Ends with a **SETUP OK** box. | 5-10 min |
| 2. Dry run | The whole pipeline in miniature: train, save to Drive, resume from Drive, evaluate, export. Ends with **DRY RUN OK**. Runs only the first time. | 4-8 min |
| 3. Throughput | Times a few minutes of real training and prints **the hours the full run will take on your GPU and how many sessions**. Runs only the first time. | 5-15 min |
| 4. Training | One progress line every few minutes (`step ... reward ...`). This is the long one. | hours |
| 5. Evaluation | 16 test walks on icy, windy terrain and 16 on plain flat ground; prints how many of 501 steps the robot stayed up. | 5-10 min |
| 5b. Reflex test | Replays the fleet's "brake, then back off the ice" moves on ice of three slipperinesses. | 2-5 min |
| 6. Export | Saves the trained policy as plain files usable outside the training code. | 1-2 min |
| 7. Videos | Three short clips, also shown in the notebook. Optional; a failure here loses nothing. | 2-5 min |
| 8. Summary | A short text of every number, saved as `summary.txt`. | instant |

A red box that starts with **STOPPED:** means the notebook refused to go on and says why (no GPU,
the GPU not usable, Drive not writable, a broken install). Nothing is lost when that happens.

## How long it takes

These are **estimates until step 3 runs on your machine**; then step 3's numbers replace them.
The repository has never timed this training on any of these GPUs, so they could be off by a
factor of two either way.

| GPU | Robots | Planning estimate for the default 200 million steps | Sessions |
|---|---|---|---|
| L4 (Colab Pro) | 8,192 | about 2-6 hours | usually one |
| A100 (Colab Pro, if offered) | 8,192 | about 1-3 hours | one |
| T4 (free tier) | 4,096 | about 6-18 hours | one or two (free sessions end after at most 12 hours) |

Each session can train for up to its time budget (20 hours on paid GPUs, 10.5 hours on a T4; set
`TIME_BUDGET_HOURS` to change it). When the budget is used up, training stops cleanly at a
checkpoint and steps 5-8 evaluate the policy as it is so far, labelled *partial*.

## If the session disconnects

1. Reconnect (the **Reconnect** button, or reopen the notebook).
2. Check the runtime type is still a GPU (**Runtime > Change runtime type**).
3. **Runtime > Run all.**

That is all. Step 1 reinstalls (5-10 minutes), steps 2 and 3 see they already passed and skip,
and step 4 prints `resuming: N of 200,000,000 steps are on Drive` and carries on from the newest
checkpoint. **Do not change the SETTINGS between sessions** of the same run; the notebook stops
if you do, because mixing two configurations would silently train a hybrid. To try a different
configuration, give it a new `RUN_NAME`.

**What a disconnect costs:** the setup again, plus the training done since the last checkpoint.
Checkpoints reach Drive about every 10.5 million steps (a few minutes on an L4). There is a smaller
cost too: the training code (brax) saves the network and its input scaling but not the optimiser's
internal state, so after a resume the optimiser restarts its running averages and the robots all
start fresh walks. In practice this is a short bump in the training curve, not a reset; the
learned walking carries over.

## Where the results are

Everything is in **`MyDrive/himalaya/<RUN_NAME>/`** (with `-baseline` added for the baseline recipe):

| File or folder | What it is |
|---|---|
| `progress.json` | Steps done so far, updated at every checkpoint. Open it any time to check progress. |
| `segments/` | The checkpoints. This is what resuming reads. Do not edit. |
| `eval.json` | **The result**: survival on the icy terrain and on flat ground, every rollout listed. `eval_partial_<steps>.json` is a progress check of an unfinished run. |
| `reflex_probe.json` | How often the policy fell doing the fleet's reflex moves at each ice friction. |
| `export/` | The trained policy as plain files (`policy.npz`, `policy_numpy.py`, `policy.onnx`, `policy_layout.json`). |
| `videos/` | The clips from step 7, if rendering worked. |
| `checkpoints/` | The evaluated checkpoint in the layout the repo's viewers (`gpu_view.py`, `local_view.py`) expect. |
| `throughput.json`, `versions.txt`, `logs/` | Speed measurement, exact package versions, and full logs of every step. |
| `summary.txt` | Every number above in one short text. |
| `_preflight/` | Leftovers of the dry run. Safe to delete. |

## What to send back

`summary.txt` is enough to read the result. For a full picture send the whole
`MyDrive/himalaya/<RUN_NAME>/` folder (a shared Drive link works), or at least `summary.txt`,
`eval.json`, `reflex_probe.json`, `throughput.json`, `versions.txt` and the `export/` folder. If
anything stopped with an error, add the `logs/` folder.

## Settings you might change

All in the first code cell.

- `RECIPE`: which training. The default, `curriculum_plain`, lowers the friction floor in three
  stages (0.4, then 0.15, then 0.05) with wind and ice bands off; the repo found each of those on
  its own stops the policy learning to walk. `curriculum_full` keeps wind and bands on,
  `ice_full` is everything on from the start, `baseline` is the stock policy for comparison
  (run it as a separate run with the same seed and steps for a fair A/B).
- `TOTAL_TIMESTEPS`: 200 million is Playground's default for this robot.
- `NUM_ENVS`, `TIME_BUDGET_HOURS`: leave at `None` to let step 1 choose from the GPU.
- `RENDER_VIDEO`, `RUN_REFLEX_PROBE`: switch the optional steps off.

Weights & Biases logging is off; the notebook never sends anything anywhere except your own Drive.

## Using the policy in the fleet

The exported policy is **not** a drop-in replacement for the fleet's walking policy in
`newton_track/fleet_sim.py`: it was trained for a 29-joint robot with no hands, different joint
gains and a different standing pose, and it expects a gait-clock input the fleet does not
provide. `export/policy_layout.json` documents every input and output it needs. Running it in the
fleet requires an adapter and a check in Newton first.

## For the maintainer

- The notebook clones the public repository at commit `7be3b31` and applies
  `colab/train_ice.diff`, which adds `--resume`, `--eval-only`, `--time-budget-min`,
  `--checkpoint-steps` and `--no-video` to `train_ice.py`. Without `--resume` the script behaves
  exactly as before on Hugging Face. If the patch is committed, the notebook detects it and skips
  applying it.
- `colab/export_policy.py` is the exporter (also embedded in the notebook).
- The second code cell holds copies of `colab/train_ice.diff` and `colab/export_policy.py` (plus two
  small helper scripts), so the notebook needs nothing but the public repository. If you change
  either file, update its copy in that cell too.
