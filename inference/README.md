# Inference wrappers

These modules load the released checkpoints evaluated in *JEPA's Last Exam* and return the raw scores behind the per-example tables. The public score package leaves out the rows of four sources without a clear licence, so some outputs have no counterpart there. They read the input archives of the [dataset](https://huggingface.co/datasets/openhe/jepa-le).

**Status.** The scoring code is the code of the study. This packaged version was run on a GPU for every checkpoint and task in the table below, 50 runs in total, on two to seven examples each. It was compared with the scores of the study, or for `kitchen` with the unpublished cost matrices behind them, because the released table holds accuracies only. One of the test recordings, used for `cadence`, `location`, `location_levels`, `reuse` and `images`, is a PushT expert recording. Its scores are not in the public package, so this part of the comparison cannot be repeated with that package.

The criterion was fixed before the runs: every value within 0.001 of the largest value in its row, and the same decision on every pair. Over 7,086 values:

| Task | Largest relative difference | Decisions that changed |
|---|---:|---:|
| `cadence` | 0.00039 | 0 |
| `cadence`, single random draws of DFoT | **0.0040** | 0 |
| `location` | 0.00032 | 0 |
| `location_levels` | 0 | 0 |
| `reuse` | 0.000011 | 0 |
| `images` | 0.000031 | 0 |
| `pusht` | 0.000034 | **4** |
| `tworoom` | 0.000033 | 0 |
| `kitchen` | 0.0000037 | not checked |

Two entries miss the criterion.

- Single DFoT draws differ by up to 0.4%. DFoT samples in 50 steps with reduced precision, and the test used another GPU type than the study. An earlier repeat of the study code on the GPU type of the study gave identical values. The means over three draws, which the results use, are within the criterion.
- Four LeWAM comparisons in the `copied_frame` control of `pusht` changed. Both plans show the same image there, so the true difference is zero. The released values differ by about 0.0000001 and the test gave exactly zero. No result uses these comparisons.

Not tested: a repeat of the wrappers on the GPU type of the DFoT run of the study (planned, not run), `prepare` with its downloads, and complete archives. The tests used existing weights and small archives made from the inputs of the study.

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
| `cadence` | `speed*.zip`, `rails.zip` | `v1l v2l v2g v21g vj21_2b mae_k400 mae_ssv2 dinof latentf dfot_k600` | `cos` for V-JEPA, otherwise the metric named in `primary`, with costs negated. Rows `pred_slow, pred_fast, still, blank`, columns `future_slow, future_fast`. The copy rows are `hold_future` for V-JEPA and `hold_slow, hold_fast` otherwise |
| `location` | `trajectory*.zip` | `v2l v2g v21g` | `activity`, entries 1 to 16, correlated with the RGB change map |
| `location_levels` | `trajectory.zip` | `v21g` | `measurements.prediction.levels`, last level |
| `reuse` | `trajectory*.zip` | `v1l v2l v2g v21g vj21_2b` | `ladder[window].flat` and `.isolated`: normalized inner products of `jump, fed, given, hold2, copy_given` with `t2` |
| `images` | `trajectory*.zip`, `view*.zip`, `goal.zip` | all V-JEPA, `dino ijepa_h levjepa_l ok_dino ok_ibot ok_lejepa` | `l2` |
| `pusht` | `branches.zip`, `branches-precision.zip` | keys ending in `_pt` | step 25, `visual`: `pred_true, true_true, restart_true, hold15_true, pred_init` |
| `tworoom` | `rooms.zip` | keys ending in `_rooms` | `goal_cost`: `pred, truth, restart, mid` |
| `kitchen` | `kitchen.zip` | `robojepa22m` | `pred_true, true_true, reset_true, hold40_true` |

Not included: location for the seven predictors other than `v2l`, `v2g` and `v21g`, V-JEPA 2.1 g with 256-pixel input, the choice among many PushT plans, the replaced pusher states, the risk test, whose recordings and scores are not released, the donor reference for DINO-Foresight, the nine-draw repeat, optical flow, and the code that builds inputs or summary tables.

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
