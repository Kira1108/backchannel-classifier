# Project instructions

## Purpose and scope

This project builds small, fast, local text classifiers for conversational turn-taking. Its current task is **user backchannel detection while the bot is playing audio**. It is not audio endpoint detection or prediction of when the bot should produce a backchannel.

- Input: the user's currently available streaming STT text.
- `1`: allow the bot to continue; treat this input as an ignorable backchannel.
- `0`: interrupt the bot and let normal user-input handling take over.
- During bot playback, standalone acknowledgments such as “嗯”, “对”, “好的”, and “是的” are allowed by product policy, even if they might be answers in another context.
- After bot playback ends, use normal input handling; these labels do not govern that state.
- Re-evaluate on STT updates. “对对” can be allowed, then “对对，但是先停一下” must be reconsidered. Never use future transcript text to classify an earlier prefix.

## Working style

- Make small, reviewable changes. The user prefers incremental implementation over large rewrites.
- Use simple reusable classes with explicit configuration and clear responsibilities. Avoid needless abstractions, hidden downloads, and duplicated orchestration.
- Prefer inexpensive statistical models and practical features before adding neural networks. No LLM, external inference API, pretrained checkpoint, or GPU is required for the existing baseline.
- Preserve original data, previous runs, and human annotations. Write experiments to new run directories. Do not silently replace the selected production model or deploy anything.
- Work in this project directory. Do not modify the separate Smart Turn audio project unless explicitly requested.

## Layout

- `data.xlsx`: source workbook; labeled records are in sheet `样本`.
- `bcmodel/data.py`: workbook loading, normalization, and connected-group assignment.
- `bcmodel/model.py`: v1 classifier and common saved-model loader.
- `bcmodel/features.py`: reusable structural features.
- `bcmodel/model_v2.py`: v2 classifier with optional structural features.
- `bcmodel/trainer.py`, `train.py`: baseline training and reporting.
- `train_v2.py`: bounded validation-only model search, using the saved v1 split.
- `predict.py`: CLI inference for v1 or v2 models.
- `tests/`: behavioral tests.
- `runs/`: versioned models, reports, predictions, errors, and dependency snapshots.

## Setup and commands

Python 3.10+; use the project virtual environment. Dependencies are in `requirements.txt`.

```bash
# From the project root; use this interpreter for every command below.
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v

# Use NEW output directories; existing runs must not be overwritten.
.venv/bin/python train.py --data data.xlsx --output runs/experiment_new
.venv/bin/python train_v2.py --output runs/experiment_v2_new
.venv/bin/python predict.py --model runs/optimized_v2/model.joblib '对对' '对对但是先停一下'
```

On a fresh checkout, create `.venv` with `python3 -m venv .venv` first. `train_v2.py` requires the original data hash and v1 split assignments; do not bypass its checks after changing the data. Establish a new versioned split when needed.

## Data contract

- Required source columns: `id`, `text`, `label`.
- A nonempty numeric `human_label` (0 or 1) overrides `label`.
- Exclude records with `review_status` equal to `排除` or `excluded`.
- Preserve `group_id` and `utterance_id`. Related rewrites, contrastive examples, streaming prefixes, and normalized duplicate texts must stay in the same split, using connected components where memberships overlap.
- Reject conflicting labels for identical normalized text rather than silently resolving them.
- Only `text` enters the classifier. Do not leak `reason`, `category`, `difficulty`, labels, or review fields into features.
- Do not remove negation or reversal words during normalization. Preserve the meaning of phrases such as “不是让你继续” and “不用停，你继续”.
- Empty or entirely out-of-vocabulary input defaults to interruption, not permission to continue.
- The initial workbook contains synthetic, unreviewed examples. Check the current file rather than assuming its row count or review status remains unchanged. Never describe synthetic labels as independent human gold labels.

## Training and evaluation

- Fit vocabulary, TF-IDF statistics, feature encoders, and classifier parameters on training data only.
- Select hyperparameters and the operating threshold on validation data only. Preserve the fixed split for comparable experiments; never search seeds or candidates by test performance.
- Retain a held-out test set. If its errors have influenced subsequent design, describe subsequent results as iterative comparisons, not fresh blind evaluation. This already applies to v2: v1 test errors were inspected before v2 was designed.
- Default objective: maximize backchannel recall subject to an empirical validation false-pass-rate cap of 5%. This is an experiment setting, not a production guarantee; allow explicit configuration.
- Report both recall and interruption reliability. An always-interrupt classifier has zero false passes but provides no backchannel benefit.
- `FP`: target 0 predicted 1; a real interruption was incorrectly ignored.
- False-pass rate = `FP / (TN + FP)`.
- Backchannel recall = `TP / (TP + FN)`.
- Backchannel precision = `TP / (TP + FP)`.
- Include confusion-matrix counts and denominators. Report a zero-predicted-positive precision convention explicitly when relevant.
- Logistic-regression outputs are uncalibrated classification scores unless independent calibration has actually been performed.
- Benchmark warm batch-1 inference including normalization and feature extraction. State that STT, network latency, cold startup, and concurrency are excluded.
- Do not claim online readiness from synthetic test performance. Approximately 80% recall can be useful if real-production evaluation also shows acceptable false passes; it does not mean an 80% reduction in all interruption errors.

## Outputs and validation

Every completed training experiment must save its model and results to files, not just terminal output:

- `model.joblib`: estimator, threshold, model-format version, and necessary configuration.
- `metrics.json` and `metrics.md`: metrics, definitions, selection protocol, limitations, dataset SHA256, configuration, and runtime versions.
- `predictions.csv`: record IDs, split assignments, targets, scores, and decisions.
- `test_errors.csv`: retained-test errors, including false passes and missed backchannels.
- Search results and interpretable feature weights when applicable.
- `environment.txt`: exact dependency versions.

Run relevant tests after code changes. Verify saved-model reload predictions, split isolation, source hash, and empty/unknown-input behavior. Keep v1/v2 model loading compatible. Joblib uses pickle: load only trusted model files.

Consult `README.md` and each run's reports for current results. State regressions and tradeoffs candidly; do not call a model universally better when recall improved at the expense of more false passes.
