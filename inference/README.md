# Inference wrappers

These modules load the released checkpoints evaluated in *JEPA's Last Exam* and return the raw scores behind the per-example tables. The public score package leaves out the rows of four sources without a clear licence, so some outputs have no counterpart there. They read the input archives of the [dataset](https://huggingface.co/datasets/openhe/jepa-le).

**Status.** The scoring code is the code of the study. This packaged version was run for the checkpoints and tasks below, on a few examples each, and compared with the scores of the study. For `kitchen` the comparison uses the unpublished cost matrices, because the released table holds accuracies only. Some test recordings are PushT expert recordings. Their scores are not in the public package, so this part of the comparison cannot be repeated with that package.

The criterion was fixed before the runs: every value within 0.001 of the largest value in its row, and the same decision on every pair.

| Task | Checkpoints | Largest relative difference | Decisions that changed |
|---|---|---:|---:|
| `cadence` | all ten, `v21g_256` | 0.00039 | 0 |
| `cadence`, single random draws | `dfot_k600` | **0.0040** | 0 |
| `location` | all except `dfot_k600` | 0.00032 | 0 |
| `location` | `dfot_k600` | **0.0096** | 0 |
| `location_levels` | `v21g` | 0 | 0 |
| `reuse` | all five | 0.000011 | 0 |
| `images` | all | 0.000031 | 0 |
| `pusht` | all ten | 0.000034 | **4** |
| `pusht_plans` | all ten | 0.000031 | 0 |
| `pusht_state` | both | 0.0000077 | 0 |
| `tworoom` | all | 0.000033 | 0 |
| `kitchen` | `robojepa22m` | 0.0000037 | not checked |
| `reference` | `dinof` | 0.00000054 | 0 |
| `risk` | `hjepa_pt salt_pt lewm_pt` | same nearest neighbours | 0 |

Two entries miss the criterion.

- **DFoT** samples in 50 steps with reduced precision, and its samples depend on the type of GPU. For `cadence`, single draws differ by up to 0.4% on another GPU type, and the means over three draws are within the criterion. On the GPU type of the study this package gives identical values. For `location`, single draws differ by up to 1.8% and the means by up to 1%. The H200 and the RTX 3090 differ from each other by the same amount. No decision changed.
- **LeWAM.** Four comparisons in the `copied_frame` control of `pusht` changed. Both plans show the same image there, so the true difference is zero. The released values differ by about 0.0000001 and the test gave exactly zero. No result uses these comparisons.

The checks of `location`, `pusht_plans`, `pusht_state`, `reference` and `v21g_256` on an RTX 3090 used a new environment and newly downloaded weights. `location_scores` reproduces the 40,185 public rows that it covers exactly from the stored maps, and `regret` reproduces the 20 values of the paper from the released scores.

`risk` was run on a CPU for 32 starts, as in the study. The neighbours and the Brier scores are identical.

Not tested: complete archives with the models, and `risk` with the other five checkpoints.

## Setup

Python 3.11 with torch 2.7.1, torchvision 0.22.1, transformers 4.57.6, timm 1.0.22, safetensors 0.6.2, einops 0.8.1, numpy and requests. DFoT and Latent-Foresight also need the packages in `jle_models/dfot-requirements.txt`, installed into a separate folder that is not on the Python path:

```sh
export JLE_WEIGHTS=/path/to/weights
python3 -m pip install --no-deps --require-hashes --target "$JLE_WEIGHTS/dfot_libs" -r jle_models/dfot-requirements.txt
python3 -m jle_models prepare lewm_pt dinof     # weights and model definitions, pinned by SHA-256
```

`prepare` downloads each checkpoint and the model definition files from the original authors at a fixed revision. The V-JEPA 2 and 2.1 checkpoints L, g and B/L, and DINOv2 L, are the exception. Download them from the addresses in `jle_models/base_weights.json` into `$JLE_WEIGHTS`. All V-JEPA 2 and 2.1 models need the [V-JEPA 2 source](https://github.com/facebookresearch/vjepa2) at commit `204698b45b3712590f06245fbfba32d3be539812` in `$JLE_WEIGHTS/upstream/vjepa2-204698b45b3712590f06245fbfba32d3be539812`.

## Run

```sh
python3 -m jle_models pusht lewm_pt branches.zip out.json
```

| Task | Archives | Checkpoints | Fields that enter the released tables |
|---|---|---|---|
| `cadence` | `speed*.zip`, `rails.zip` | `v1l v2l v2g v21g v21g_256 vj21_2b mae_k400 mae_ssv2 dinof latentf dfot_k600` | `cos` for V-JEPA, otherwise the metric named in `primary`, with costs negated. Rows `pred_slow, pred_fast, still, blank`, columns `future_slow, future_fast`. The copy rows are `hold_future` for V-JEPA and `hold_slow, hold_fast` otherwise |
| `location` | `trajectory*.zip` | `v1l v2l v2g v21g v21g_256 vj21_2b mae_k400 mae_ssv2 dinof latentf dfot_k600` | `activity`, entries 1 to 16, correlated with the RGB change map. `alternative.prediction` gives the rows `prediction_other_distance` |
| `location_levels` | `trajectory.zip` | `v21g` | `measurements.prediction.levels`, last level |
| `reuse` | `trajectory*.zip` | `v1l v2l v2g v21g vj21_2b` | `ladder[window].flat` and `.isolated`: normalized inner products of `jump, fed, given, hold2, copy_given` with `t2` |
| `images` | `trajectory*.zip`, `view*.zip`, `goal.zip` | all V-JEPA, `dino ijepa_h levjepa_l ok_dino ok_ibot ok_lejepa` | `l2` |
| `pusht` | `branches.zip`, `branches-precision.zip` | keys ending in `_pt` | step 25, `visual`: `pred_true, true_true, restart_true, hold15_true, pred_init` |
| `pusht_plans` | `plans.zip` | keys ending in `_pt` | `pred_goal` and `true_goal`, plans in rows and goals in columns. `pusht_pool` orders the goals by `goal_parking` of `index.json` |
| `pusht_state` | `branches.zip`, complete | `dinowm_pt jepawm_pt` | `pusher_state`: `true`, `mean`, `other_start`. Step 25, `visual`: `pred_true, true_true` |
| `tworoom` | `rooms.zip` | keys ending in `_rooms` | `goal_cost`: `pred, truth, restart, mid` |
| `kitchen` | `kitchen.zip` | `robojepa22m` | `pred_true, true_true, reset_true, hold40_true` |
| `reference` | `speed-extra1.zip` to `speed-extra4.zip` | `dinof` | `smooth_l1`, negated. Rows `still, other_window, donor_0, donor_1, donor_2` are `still, same_record, donor0, donor1, donor2` of `cadence_neutral`, columns `future_slow, future_fast` |
| `risk` | not released | `lewm_pt intact_pt salt_pt hjepa_pt lewam_pt flexi_pt epi_pt l2wm_pt` | none, the scores are not released |

Two steps need no GPU:

```sh
python3 -m jle_models location v1l trajectory.zip maps.json
python3 -m jle_models.location_scores trajectory.zip maps.json scores.csv
python3 -m jle_models pusht_plans lewm_pt plans.zip out.json
python3 -m jle_models.regret out.json plans.zip scores/pusht_pool_plans.csv.gz
```

- **Location.** `location_scores` computes the RGB change map, the correlations and the decisions. Its rows join to the public records through `input_sha256`, which is `trajectory_sha256` in `records.csv`. Every map is measured against the last two observed frames repeated, also for `last`, whose forecast starts from the last frame alone. The distance is 1 - cosine for V-JEPA, smooth L1 for DINO-Foresight and mean squared error for the rest.
- **PushT plans.** `regret` prints the normalized regret over the starts in `out.json`: 0 is best and 1 is a uniform random choice. The paper uses all 128 starts, so a value with `--limit` is not a paper value.
- **Pusher state.** The other start is the next one in sorted order over the complete archive. The task stops with another archive unless `--any-archive` is given. Its other starts then differ from those of the study.
- **Reference.** `reference dinof speed-extra1.zip out.json --records records.csv` scores the forecasts from the frames of other recordings listed in `jle_models/donors.json`. They come from the same source and batch and match in clock and duration. The list covers 600 records of TC PRIMED, BridgeData V2, Argoverse 2 and ARKitScenes. The inputs of the last two must be rebuilt from their providers. `--donors` accepts another list.
- **Risk.** Only the code is released, because we found no clear licence for the recordings. `risk.py` describes the input format, and `risk.brier` computes the Brier score from the neighbours and the recorded outcomes. The five command summaries of the paper are `pusher_last5`, `pusher_final`, `pusher_path`, `net_command` and `command_path`. They need no GPU and give the neighbours of the study for all 132 starts.

Not included: the nine-draw repeat, optical flow, image registration, and the code that builds inputs or summary tables.

## Licences

The wrappers are released under the MIT License, see `LICENSE`. They contain no model definition or weight of another project. `videomae.labels` follows the target normalization of Hugging Face Transformers (Apache 2.0). The files fetched by `prepare` keep their own terms:

| Project | Code |
|---|---|
| Stable Worldmodel (LeWM, EpiWM), DINO-Foresight, INTACT, H-JEPA, DFoT, SALT, LeWAM, FlexiWorld | MIT |
| Latent-Foresight | MIT according to its README, no licence file |
| DINOv2, L2WM | Apache 2.0 |
| V-JEPA 1, JEPA-WMs, LeVJEPA 1.5 | CC BY-NC 4.0 |
| RoboJEPA | CC BY-NC-SA 4.0 |

Licences of the checkpoints are recorded in `jle_models/weights.json`. The two L2WM checkpoints state none.
