# BankRisk AI | Pranay Roy
### Predicting next-month credit card default under a review budget

Download and open [BankRiskAI_Report.html](BankRiskAI_Report.html) in a browser to present the project. No installation, server or network is needed for its calculations. Compare nine models, move capacity from 1% to 50% and watch the number of defaults captured change. Only aggregate data is embedded.

Open [BankRiskAI_Advanced.ipynb](BankRiskAI_Advanced.ipynb) in Google Colab to study the executed analysis or choose Runtime → Run all to repeat data acquisition, tuning, training, calibration and testing. CPU is sufficient. This notebook is self-contained. Its saved output comes from a local CPU run. It downloads the public dataset and uses temporary storage. The last cell builds a private archive. Use the separate project folder for the dashboard, API and extra audits.

## Run with Docker

On Windows with Docker Desktop running in Linux container mode, double-click [Start_Docker.bat](Start_Docker.bat). The first run builds the image, downloads the dataset from UCI and trains all nine candidates. Later starts reuse the verified models in the local Docker volume. See [Docker and GitHub Actions](OPERATIONS.md) for exact commands, tests and troubleshooting.

## Architecture

```mermaid
flowchart TD
    A[UCI credit histories] --> B[Data checks and stratified split]
    B --> C[Tabular features]
    B --> D[Six monthly observations]
    C --> E[Tuned trees and stacking]
    C --> F[Logistic regression and ANN]
    D --> G[LSTM, GRU and hybrid]
    C --> G
    E --> H[Validation by average precision]
    F --> H
    G --> H
    H --> I[Probability calibration]
    I --> J[Review simulation and audit]
    I --> K[FastAPI scoring]
    J --> L[Streamlit dashboard]
    K --> L
```

[Benchmark metrics](results/metrics.csv) · [Validation ranking](results/validation.csv) · [Review results](results/policies.csv) · [Bootstrap intervals](results/intervals.csv) · [CI workflow](../../.github/workflows/ci.yml)

This repository includes the executed notebook, offline report and aggregate results. Training creates the private models and account-level outputs locally. The first training run needs access to UCI. The included GitHub Actions workflow is configured to run training and tests on pushes to main and pull requests.

## What the experiment established

On 3,000 validation accounts, XGBoost had the highest average precision (0.5518). This is the selection criterion because early retrieval of defaults matters. XGBoost stays selected even though the three-tree stack ranks slightly better on the repeat test benchmark. The earlier version had already evaluated these 4,500 test accounts. Treat comparisons as exploratory until independently replicated on another cohort.

| Model | Test ROC-AUC | Test average precision | Defaults identified in 450 reviews |
|---|---:|---:|---:|
| XGBoost | 0.7832 | 0.5708 | 318 |
| Stacked trees | 0.7863 | 0.5732 | 316 |
| LightGBM | 0.7847 | 0.5713 | 318 |
| CatBoost | 0.7861 | 0.5708 | 316 |
| ANN + LSTM | 0.7785 | 0.5531 | 312 |
| ANN | 0.7751 | 0.5529 | 314 |
| Logistic regression | 0.7610 | 0.5271 | 304 |
| LSTM | 0.7498 | 0.5204 | 298 |
| GRU | 0.7437 | 0.5196 | 302 |

Of 995 actual defaults, XGBoost identified 318 and missed 677. The queue included 132 nondefaults. Precision was 70.67%, recall 31.96% and lift 3.20× relative to 22.11% prevalence. One random queue found 99 defaults. The original LightGBM found 316. A difference of two cases is too small to claim a reliable improvement. Paired bootstrap intervals condition on fixed models. The precision difference between selected and hybrid queues spans zero.

**Reproducibility check.** A fresh Python 3.12 CPU run reproduced all nine models’ reported test metrics within 0.000001. The [independent score check](results/verification.csv) joins test IDs to the original labels. The split has no shared account IDs. Of 4,500 test accounts, 124 match training accounts on all 19 raw financial inputs. After excluding these matches, 308 of 437 reviews captured defaults (70.48% precision, 0.7819 ROC-AUC). This sensitivity check uses the same fitted model and does not substitute for external validation.

**Calibration.** XGBoost test Brier loss changed from 0.13326 to 0.13333 after calibration. Calibration did not improve that metric. Group predicted probabilities and review rates both use the validation-selected model.

**Simulated value.** Ranking by probability times the latest positive bill emphasizes larger exposures. The selected loss queue found 234 defaults versus 318 for probability alone. With 45% severity, 30% prevention and NT$100 per review, simulated net benefit equals 0.45 × 0.30 × selected defaulted exposure less review costs. Adding one standard deviation of dropout predictions to the hybrid score before weighting by exposure changed simulated benefit by +NT$938. The 95% paired interval was roughly −NT$102,569 to +NT$150,252. There is no clear gain. These data contain no observed review intervention or realized savings.

**Audit and interpretation.** XGBoost SHAP values rank the latest repayment status, worst status and count of delayed months highest by mean absolute raw-score contribution. The selected queue reviewed 9.43% of female accounts and 10.86% of male accounts. Default capture rates were 32.21% and 31.63% respectively. The group audit is descriptive. No causal, fairness or operational suitability claim follows.

## Reproduce from the source folder

Python 3.12 with a virtual environment is recommended. Windows users with the Python launcher can double-click Start_Dashboard.bat after extracting the whole folder. It creates a virtual environment and installs dependencies and trains the models on first use. The Windows launchers require a Windows machine. See OPERATIONS.md for the scope of the checks. For manual setup use the following commands. On Windows replace the activation line with .venv\Scripts\Activate.ps1 in PowerShell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python train.py --out run
python audit.py run
python verify_results.py run
python -m unittest -v
python -m streamlit run dashboard.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501 and try changing capacity to 20% (900 reviews). Group, stress and interval tables are fixed reports. Example scoring uses a fictional six-month history. Stop with Ctrl+C. Only load trusted local artifacts.

To retrain into a fresh directory, run these in order. The HTML export replaces the local report, so keep a copy if needed.

```bash
python train.py --out run_new
python audit.py run_new
python verify_results.py run_new
python report.py run_new
```

Set RUN to run_new for the API, tests and dashboard. Use `export RUN=run_new` on Linux or `$env:RUN="run_new"` in PowerShell. Default is run. For optional MLflow tracking install mlflow==3.19.0, train with --track in a new directory and start `mlflow ui --backend-store-uri sqlite:///run_new/tracking.db` from this folder. CSV results and model artifacts are portable. The tracking database is local only.

## Experiment design

1. **data.py** verifies the source archive checksum. If missing it downloads the original UCI archive. Nineteen raw financial fields plus twenty derived fields produce 39 features. April through September are oldest to newest. Features include delay streaks, payment coverage and utilisation. Nonpositive prior bills contribute zero coverage. Status, bill/limit and payment/limit form the six-step sequence. ID, sex, age, education and marital status are excluded from the predictors.
2. **train.py** stratifies 30,000 unique clients into 18,000 training, 3,000 validation, 4,500 calibration and 4,500 test rows with seed 42. SQLite summarizes partitions. Median imputation and scaling for logistic and neural models fit on training data. Neural checkpoint selection reserves 12% of training rows for early stopping. Test rows are mapped in test_order.csv. splits.csv follows original input order.
3. **search.py** uses ten Optuna trials per tree family, five stratified training folds per trial and mean fold average precision. The logistic stack learns from out-of-fold logits of the tuned trees. The tuning and stack folds overlap. The independent validation set selects the candidate. Fold scores are tuning diagnostics. The extra five-fold LightGBM check compares the same tuned settings on raw inputs (0.5528) versus engineered features (0.5617). This is a conditional comparison, since tuning used engineered features.
4. **neural.py** trains ANN, LSTM, GRU and hybrid networks with AdamW and binary cross entropy. For the hybrid, average 30 stochastic probabilities before calibration. Spread is the standard deviation of separately calibrated dropout draws. It measures model variability only. Repeated hybrid scores may differ.
5. **decision.py** calculates review outcomes and stress scenarios. Each model uses a logistic calibrator fitted to log odds on calibration accounts. Check raw versus calibrated Brier and log loss before claiming any calibration benefit. Two 500-resample bootstraps rebuild test queues. Sampling variation from refitting and model selection is excluded.
6. **audit.py** verifies the test ID order, checks XGBoost contribution sums against raw margins and builds model capacity curves. LightGBM SHAP uses 3,000 test rows. XGBoost SHAP uses the full test set. The dashboard reads the saved CSVs. The offline report uses aggregate values only.

## Local services

Run `python -m uvicorn api:app --host 127.0.0.1 --port 8000`. Open http://127.0.0.1:8000/docs and send example.json to POST /score. GET /health reports the selected model. Input arrays require six values each, oldest first. No authentication is included. Keep the services local.

Run `python monitor.py run new_batch.csv` to check an independent input batch with LIMIT_BAL, PAY_6 through PAY_2 and PAY_0, BILL_AMT1–6 and PAY_AMT1–6. The feature contract rejects missing and nonfinite inputs. The monitor flags mean shifts above 0.3 training standard deviations or undefined comparisons. This offline diagnostic cannot establish future performance.

## Source and limitations

I. Yeh (2009), [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The loader fetches the original archive directly from UCI. The features, model predictions, summaries and visualizations are derivatives. This is an educational study of a historical Taiwan credit card cohort, separate from Kaggle Home Credit. No future-period or external population validation was possible. Keep individual histories and exports private. Do not use this project for lending decisions.
