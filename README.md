# JEPA’s Last Exam

**Zhewen He, Junyi Hu, Jiazhao Liang, Haomian Huang, Yi Fang**  
New York University

[Project page](https://openhe-hub.github.io/jepa-le/) · [Hugging Face dataset](https://huggingface.co/datasets/openhe/jepa-le) · [Sources and reuse](SOURCES.md)

What does a world model remember when two histories end in the same frame? JLE tests state discrimination, use of history, action consequences, prediction reuse, goal choice and risk across six domains.

This release includes the **Rails** simulation task, a scorer for six types of readout and aggregate results from the temporal benchmark. It supports local evaluation with visible labels. There is no hidden test server or overall model ranking.

## Run one real example

Use Python 3.11+ from this directory. The sample requires NumPy, runs on CPU and includes one simulated table with four presentations. No model weights or network access are needed after installing NumPy.

```sh
python3 -m pip install -r requirements.txt
python3 rails.py
python3 -m unittest -v test_kit
```

The eight rows separate rail spacing, continuation type and speed. Each row reports one paired trial in the sample. Download [rails.zip](https://huggingface.co/datasets/openhe/jepa-le/resolve/main/rails.zip) from the companion JLE dataset for all 128 tables. Keep the ZIP intact.

```sh
python3 rails.py path/to/rails.zip
```

## Evaluate a model

Each table has two disks. We vary the direction of one disk and keep the other disk’s motion fixed. Under narrow spacing only the fast disk hits a rail. Two histories end at the same image. Each has a different correct continuation among the same two candidates. Both choices must be correct to pass.

Implement a function that receives one eight-frame RGB history and returns a scorer for one four-frame RGB candidate. Each array is uint8 with 256 × 256 pixels per frame and channels last. Predict once before looking at candidates. Return a higher value for a better match. Keep each history independent.

```python
from rails import evaluate, predict
for result in evaluate('sample.zip', callback=predict):
    print(result['panel'], result['metrics']['paired'])
```

The included reference finds the two colored disks, extrapolates their centers one step at constant velocity and scores the first candidate frame by negative squared distance. It is a small baseline for testing the interface. For endpoint trials the final frame repeats four times. Report the eight conditions separately. Use the table as the resampling unit.

## Score saved predictions

The [format guide](FORMAT.md) specifies paired choices, feedback comparisons and event probabilities. The example below generates artificial values for a scorer check. Choose a fresh output directory.

```sh
python3 example.py toy
python3 score.py toy/private.jsonl toy/predictions.jsonl
```

## Test temporal cadence

For released cadence archives listed in [the input inventory](https://huggingface.co/datasets/openhe/jepa-le/blob/main/panels.csv), keep the original ZIP name. Run `python3 cadence.py speed.zip` with the corresponding downloaded file. A subset has its own denominators. Use the score replay below to check the entire six-domain comparison.

```python
from cadence import evaluate
from history import predict
print(evaluate("speed.zip", callback=predict))
```

The callback receives a copy of one eight-frame history and a 16 × 16 patch mask. Return a function that scores one four-frame candidate. The reference compares the last visible RGB step with each continuation’s average step size. Histories and candidates are shuffled independently. A single preference cannot pass both decisions. The standalone `history.py` adapter also supports authorized original pack directories.

## Scope

The six-domain temporal study includes 1,300 records and 2,600 windows across 1,073 source groups. Ten configurations completed the cadence comparison. The broader study includes 36 checkpoints across 19 method groups. Different interfaces support different questions.

The companion dataset describes the four aggregate CSV tables. The offline project page in `docs/` includes the tables and a gallery of 108 pilot examples. Filter by domain or question, select a scene to compare frames, and use the arrow keys to move between examples. These are illustrations from a separate pilot. They do not count toward the temporal evaluation. The small starter ZIP omits that directory. The gallery combines selected observations with explicitly labeled schematic illustrations. All model readings come from the original pilot inputs. Full source recordings, weights and private labels from the temporal study are excluded. Full reruns of the six-domain models require additional upstream access.

## Check the reference run

With the included centroid baseline, the paired rate is 0 for narrow rails with fast motion and endpoint-only candidates. Each of the other seven conditions scores 1 on the full 128 tables. Constant velocity predicts the first moving frame well, but misses the reversal at the endpoint. This is a geometry-specific control, with explicit access to the disk colors through pixel saturation.


## Replay the six-domain comparison

Download [trials.csv](https://huggingface.co/datasets/openhe/jepa-le/resolve/main/trials.csv), [batches.csv](https://huggingface.co/datasets/openhe/jepa-le/resolve/main/batches.csv) and [cadence.csv](https://huggingface.co/datasets/openhe/jepa-le/resolve/main/cadence.csv) into one directory. Run `python3 replay.py path/to/directory` from the [code repository](https://github.com/openhe-hub/jepa-le). This verifies all 90 batch counts and all 70 sets of point estimates without a GPU.

Each of the 26,000 trial rows contains one model’s two-by-two scores for one window. In ss, sf, fs and ff the first letter gives the history and the second the continuation. The letters s and f indicate short and long sampling intervals. Higher scores win, with costs negated and a tolerance of 0.000001. The correct entries are ss and ff. Record and group IDs are opaque and shared across configurations. Use these rows to reproduce decisions, not to infer model outputs for new inputs.

## Licensing

[MIT](https://github.com/openhe-hub/jepa-le/blob/main/LICENSE) for the software. [CC BY 4.0](DATA_LICENSE.md) for original JLE data. Third-party observations retain their [source terms and credits](SOURCES.md).
