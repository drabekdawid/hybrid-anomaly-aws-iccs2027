# When Does a Lightweight Hybrid Detector Pay Off?

Code for the paper *When Does a Lightweight Hybrid Detector Pay Off? Autoencoder and Isolation
Forest Fusion on AWS Metrics and Audit Logs* (D. Drabek, A. Nowak-Brzezińska), submitted to
ICCS 2027.

The code compares three ways of combining an autoencoder (AE) with an Isolation Forest (IF) —
latent fusion, early fusion and late ECDF fusion — against IF, LOF, OC-SVM and AE on:

- **NAB `realAWSCloudwatch`**: 16 labelled CloudWatch series,
- **flaws.cloud CloudTrail logs**: 1.9 M events with semi-synthetic attack injections
  (discovery, persistence, evasion, hijack) and rule-labelled real attacks.

It also checks every input feature as a stand-alone detector, contamination of the training
data, and trimmed training.

## Layout

| Path | Contents |
|---|---|
| `src/iccs/` | data loading and features (`nab.py`, `flaws.py`), injection protocol (`flaws_eval.py`), detectors (`models.py`), metrics (`metrics.py`), statistical tests (`stats.py`) |
| `experiments/` | experiment, analysis and figure scripts |
| `scripts/download_data.sh` | downloads both datasets |

## Reproducing

Tested with Python 3.13 on CPU.

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Linux/macOS: .venv/bin/pip
.venv/Scripts/pip install vus==0.0.7 --no-deps   # reference VUS-PR implementation
bash scripts/download_data.sh

# flaws.cloud: build the feature cache, then run all experiments (about 2 h on a laptop CPU)
.venv/Scripts/python experiments/flaws_build_cache.py --seeds 10
bash experiments/run_flaws_v2.sh
bash experiments/run_package_b.sh      # window scores and spread-out attacks

# NAB
.venv/Scripts/python experiments/nab_main.py --seeds 10 --windows 12,24,48,96

# statistics, tables, figures, and a check of the numbers reported in the paper
.venv/Scripts/python experiments/analyze.py
.venv/Scripts/python experiments/trivial_analysis.py
.venv/Scripts/python experiments/robust_analyze.py
.venv/Scripts/python experiments/operating_points.py --tag main_scores
.venv/Scripts/python experiments/operating_points.py --tag realistic
.venv/Scripts/python experiments/paper_assets.py
.venv/Scripts/python experiments/verify_paper_numbers.py
```

Results are written to `results/`. Some analysis output is in Polish.

## Data

Both datasets are public and are not redistributed here: NAB
(<https://github.com/numenta/NAB>) and the flaws.cloud CloudTrail logs released by Scott Piper
(<https://summitroute.com/blog/2020/10/09/public_dataset_of_cloudtrail_logs_from_flaws_cloud/>).
