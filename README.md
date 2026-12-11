# CCMSI

## Fixed Release

Revision 2: [`v1.0-revision2`](https://github.com/Ikonwjie/CCMSI/releases/tag/v1.0-revision2).

```bash
git clone --branch v1.0-revision2 --depth 1 https://github.com/Ikonwjie/CCMSI.git
cd CCMSI
git rev-parse HEAD
```

## Environment

Linux with Bash is required. Run all commands from the repository root.

```bash
conda env create -f environment.yml
conda activate ccmsi-baselines
```

Python 3.10, PyTorch 2.1.2+cu121, Transformers 4.46.3.
Dependencies are listed in `requirements.txt`.

## Pretrained Models

```bash
python scripts/prepare_backbone.py --model gpt2 --local-path /path/to/gpt2
python scripts/prepare_backbone.py --model llama2 --local-path /path/to/Llama-2-7b-hf
python scripts/prepare_backbone.py --model qwen2 --local-path /path/to/Qwen2.5-0.5B
python scripts/prepare_backbone.py --model roberta --local-path /path/to/roberta-base
python scripts/prepare_calf.py --gpt2-path weights/gpt2
```

To download instead of using local weights:

```bash
python scripts/prepare_backbone.py --model gpt2 --download
```

Use `--revision <revision>` to select a model revision. LLaMA-2 requires authorized
access. Weights can also be placed directly in the corresponding `weights/` directories.

## Datasets

```text
dataset/
  ETT-small/ETTh1.csv, ETTh2.csv, ETTm1.csv, ETTm2.csv
  weather/weather.csv
  electricity/electricity.csv
  traffic/traffic.csv
  m4/Train/
  m4/Test/
  m4/M4-info.csv
  m4/submission-Naive2.csv
```

```bash
python scripts/prepare_data.py --dataset ETT
python scripts/prepare_data.py --dataset Weather
python scripts/prepare_data.py --dataset Electricity
python scripts/prepare_data.py --dataset Traffic
python scripts/prepare_data.py --dataset M4
```

Extract the downloaded M4 Naive2 archive to `dataset/m4/submission-Naive2.csv`.

## Experiment Commands

CCMSI defaults: seeds `42,43,44`, 20 epochs, patience 5, device `cuda:0`.
Long-term horizons: `96,192,336,720`. Baseline GPU selection: `--gpus 0`.

| Table / experiment | CCMSI command |
| --- | --- |
| Table 1 / C.1: long-term | `python run_batch.py --suite configs/suites/long_term.json` |
| Table 2: M4 | `python run_batch.py --suite configs/suites/m4.json` |
| Table 3 / C.2 / C.3: low-data | `python run_batch.py --suite configs/suites/low_data.json` |
| Table 4: zero-shot | `python run_batch.py --suite configs/suites/zero_shot.json` |
| Table 5: cross-backbone ablations, H=96 | `python run_batch.py --suite configs/suites/backbones.json` |
| Table 6: vocabulary controls | `python run_batch.py --suite configs/suites/vocabulary.json` |
| Table 7: ETTh1 cost | `python scripts/run_computational_cost.py --dataset ETTh1 --mode profile` |
| Table 8: selection rules | `python run_batch.py --suite configs/suites/selection.json` |
| C.4: short-term, H=6/12/18 | `python run_batch.py --suite configs/suites/short_term.json` |
| C.5: recent baselines | Long-term CCMSI command; baseline commands below |
| C.6: lookback L=96/192/336/512 | `python run_batch.py --suite configs/suites/lookback.json` |
| C.7: module and branch ablations | `python run_batch.py --suite configs/suites/ablation.json` |
| Extended backbone ablations, four horizons | `python run_batch.py --suite configs/suites/backbone_horizons.json` |
| C.8: CovRV / CrossVocab | `python run_batch.py --suite configs/suites/additional_controls.json` |
| C.8: RandInit tuning and evaluation | `python scripts/run_randinit_controls.py` |
| F.1: Traffic cost | `python scripts/run_computational_cost.py --dataset Traffic --mode profile` |
| ETTh1 radius sensitivity | `python run_batch.py --suite configs/suites/radius_long_term.json` |
| M4 Yearly radius / anchors | `python run_batch.py --suite configs/suites/radius_m4.json` |
| Prototype entropy / R=1 | `python run_batch.py --suite configs/suites/prototype.json` |
| Focus ablation | `python run_batch.py --suite configs/suites/focus.json` |
| Token switching / vocabulary utilization | `python run_batch.py --suite configs/suites/token_switching.json` |
| Native / random vocabulary bridge statistics | `python run_batch.py --suite configs/suites/vocabulary_gates.json` |
| Hyperparameter sensitivity | `python run_batch.py --suite configs/suites/sensitivity.json` |
| Input noise | `python run_batch.py --suite configs/suites/noise.json` |

Run a single configuration or filter a suite:

```bash
python run_experiment.py --config configs/long_term/ETTh1.json
python run_batch.py --suite configs/suites/long_term.json --datasets ETTh1 --horizons 96 --seeds 42
python run_batch.py --suite configs/suites/lookback.json --lookbacks 512 --dry-run
python run_batch.py --suite configs/suites/zero_shot.json --check
```

Use `--dry-run` to list commands, `--check` to check resources, and
`--set key=value` to override CCMSI settings. Use `--set device=cpu` for CPU runs.

## Baseline Commands

| Table / experiment | Command |
| --- | --- |
| Table 1 / C.1 | `python baseline_reproduction/run.py --suite long_term --models calf,timellm,gpt4ts,patchtst,itransformer,crossformer,timesnet,micn,dlinear --gpt2-path weights/gpt2` |
| Table 2 | `python baseline_reproduction/run.py --suite m4 --gpt2-path weights/gpt2` |
| Table 3 / C.2 / C.3 | `python baseline_reproduction/run.py --suite reduced_data --gpt2-path weights/gpt2` |
| Table 4 | `python baseline_reproduction/run.py --suite zero_shot_source --gpt2-path weights/gpt2` |
| C.4: ETTh1 / ETTm1 | `python baseline_reproduction/run.py --suite short_ett --gpt2-path weights/gpt2` |
| C.4: Weather | `python baseline_reproduction/run.py --suite weather_short --gpt2-path weights/gpt2` |
| C.5: recent baselines | `python baseline_reproduction/run.py --suite long_term --models timemixer,timexer,timecma,s2ip,fsca,freqllm --gpt2-path weights/gpt2` |
| C.6: lookback | `python baseline_reproduction/run.py --suite lookback --models calf,patchtst,dlinear,itransformer,timemixer,timexer --gpt2-path weights/gpt2` |
| Input noise | `python baseline_reproduction/run.py --suite noise --gpt2-path weights/gpt2` |

Baseline options: `--datasets`, `--horizons`, `--lookbacks`, `--seeds`,
`--percent`, `--groups`, `--output-dir`, `--gpus`, `--dry-run`, `--check`.
Use `--cpu` for sequential CPU training.
The baseline commands listed above use random seeds 42, 43, and 44. The complete configuration for each run can be exported using `--export-configs`.

## Configuration Export

```bash
python run_experiment.py --config configs/long_term/ETTh1.json --dry-run
python baseline_reproduction/run.py --suite long_term --export-configs results/baseline_configs.json
```

## Aggregation

Use the manifest path printed by the experiment command.

```bash
python aggregate_results.py --manifest results/batches/<batch_id>/manifest.json
python scripts/aggregate_diagnostics.py --manifest results/batches/<batch_id>/manifest.json
python baseline_reproduction/aggregate.py --output-dir baseline_reproduction/outputs
```

For the Yearly-only radius experiment, append `--allow-partial-m4` to
`aggregate_results.py`. RandInit final-run manifests are stored under
`results/randinit_selected/<id>/manifest.json`.

Appendix E statistics:

```bash
python scripts/statistical_comparison.py --ccmsi results/batches/<batch_id>/summary/long_term_four_horizon_mean.json --baselines baseline_reproduction/outputs/four_horizon_mean_std.csv
```

## Output Paths

| Output | Location |
| --- | --- |
| CCMSI run configuration, checkpoint, metrics and epoch logs | Run directory under the configured `output_dir` |
| Batch manifest | `results/batches/<batch_id>/manifest.json` |
| Per-horizon mean / sample SD | `<manifest_dir>/summary/forecasting.{json,csv}` |
| Paired four-horizon mean / sample SD | `<manifest_dir>/summary/long_term_four_horizon_mean.{json,csv}` |
| M4 aggregate | `<manifest_dir>/summary/m4.{json,csv}` |
| Per-run mechanism diagnostics | `<run_dir>/diagnostics.json` |
| Aggregated mechanism diagnostics | `<manifest_dir>/diagnostics_summary.{json,csv}` |
| Baseline results | `baseline_reproduction/outputs/<suite>/results/<case_id>/` |
| Baseline summaries | `baseline_reproduction/outputs/summary_by_seed.csv`, `four_horizon_mean_std.csv`, `m4_mean_std.csv` |
| Per-seed computational cost | `results/computational_cost/<dataset>/<mode>/<batch_id>/seed_<seed>/<model>/cost.json` |
| Computational cost summaries | `<cost_batch_dir>/per_seed.csv`, `summary.csv`, `summary.json`, `manifest.json` |
| Statistical comparison | `results/statistical_comparison.json` |

Cost profiling defaults: seeds `42,43,44`, FP32, batch size 1, 10 warm-ups and 50 trials per seed.
Each seed uses independent training and a separate output directory. Each invocation creates a new batch directory.
`summary.csv` and `summary.json` report the mean and sample SD (`ddof=1`) across seed-level measurements, including MSE/MAE.
`per_seed.csv` preserves each seed's measurements; `train_trial_std_ms` and `inference_trial_std_ms` are within-seed timing SDs, not across-seed SDs.
Use `--seeds 42,43,44` to select seeds, `--seed 42` for a single run, or `--output-dir /path/to/new-directory` for a fresh output directory.
Place `ETTh1.csv` in `dataset/ETT-small/` and `traffic.csv` in `dataset/traffic/`.
Use `--data-root /path/to/dataset` for another dataset directory, or `--data-path /path/to/file.csv` for a CSV file.
Profiling uses the first training batch for training cost and the first test batch for inference cost, with training-only standardization.
Without `--trained-run`, profiling first runs full training with validation-based checkpoint selection.
Use `--trained-run ccmsi:42=/path/to/seed42-run` or `--trained-run patchtst:43=/path/to/seed43-result-directory` to reuse completed runs; repeat the option for each model/seed. Missing model/seed runs are trained automatically.
Forecasting MSE/MAE, checkpoint hashes and data hashes are saved with the cost measurements.
Use `--mode counts` for parameter counts without loading a dataset.

## Reference CSVs

| File in `result/` | Table / experiment |
| --- | --- |
| `LongTerm.csv` | Table 1 / C.1 |
| `M4.csv` | Table 2 |
| `LowData.csv` | Table 3 / C.2 / C.3 |
| `ZeroShot.csv` | Table 4 |
| `Extended_Ablation_AllBackbones.csv` | Table 5 / C.7 / extended backbone ablations |
| `Table6_VocabControls.csv` | Table 6 |
| `Table8_SelectionRules.csv` | Table 8 |
| `ShortTerm_TableC4.csv` | C.4 |
| `RecentBaselines.csv` | C.5 / recent baselines |
| `Lookback_Sensitivity.csv` | C.6 / lookback sensitivity |
| `Radius_Anchor_Sensitivity.csv` | Radius / anchors |
| `Prototype_Entropy_LowRank.csv` | Prototype entropy / R=1 |
| `Focus_Ablation.csv` | Focus ablation |
| `Token_Switching_Vocabulary.csv` | Token switching / vocabulary utilization |
