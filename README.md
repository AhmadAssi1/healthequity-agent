# HealthEquity Agent

An evidence-based fairness auditor for binary classification on synthetic or
de-identified healthcare data. The working CLI combines a guarded OpenAI agent
with deterministic Python tools and saves validated findings and execution traces.

The demonstration use case is 30-day hospital readmission prediction on the UCI
Diabetes 130-US Hospitals dataset. PDF reporting includes a reusable management
template for supplied binary tasks. Try the [public beta on Render](https://healthequity-agent.onrender.com/demo)
to run the bundled audit and download its A4 PDF. The public app uses the
statistical engine and accepts only synthetic or de-identified CSVs.

## Quickstart

Install Git and Python 3.12, then run the commands for your operating system.

### Windows PowerShell

```powershell
git clone https://github.com/AhmadAssi1/healthequity-agent.git
cd healthequity-agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

### macOS or Linux

```bash
git clone https://github.com/AhmadAssi1/healthequity-agent.git
cd healthequity-agent
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

Open [localhost:8501](http://localhost:8501) and go to **Demo**. Select
**Run locally without OpenAI** if shown, then click **Run demo audit**. The
results should show **14,998 observations**, **4 group attributes**, and the
**Download draft PDF (A4)** button. This path uses the bundled sample and runs
without credentials.

The commands further down assume that `python` refers to the virtual
environment. Activate it with `.\.venv\Scripts\Activate.ps1` on PowerShell or
`source .venv/bin/activate` in a POSIX shell, or use its executable as above.

## Architecture

```mermaid
flowchart TD
    Input["Bundled demo or CSV upload"] --> Validate["Validate data and map columns"]
    Validate -->|Statistical mode| Tools["Python fairness and statistics"]
    Validate -->|AI-assisted mode| Agent["Guarded OpenAI agent"]
    Agent -->|Typed tool calls| Tools
    Tools -.->|Aggregate evidence| Agent
    Agent -->|Structured draft| Gate["Validate findings against evidence"]
    Tools --> Gate
    Gate --> Result["Results, HTML and PDF"]
    Result --> Tracking["Aggregate audit records in MLflow"]
    Tracking -->|Private operations view| Monitoring["Monitoring"]
    History["Simulated Diabetes batches"] -->|Public drift view| Monitoring
```

The agent plans analyses through typed tools and receives aggregate evidence.
Python computes the metrics, tests, and intervals. The statistical path uses
the same calculation and validation tools. When an upload omits predictions,
the demo-model path can generate held-out predictions before auditing. The
web app sends aggregate audit records to MLflow when tracking is configured.
Its public Monitoring view uses the bundled drift simulation.

## Current Status

Updated December 7, 2026.

| Component | Status |
|---|---|
| Data validation | Typed column mappings; binary labels; optional scores; structural fingerprint; readable input errors |
| Demo model | LightGBM baseline, patient-level splits, MLflow artifacts and registered Version 1 |
| Fairness engine | Per-group metrics, three headline gaps, rate tests, seeded bootstrap intervals, suppression and severity policies |
| Guarded agent | OpenAI Responses adapter, corrected analysis plans, strict output schemas, execution budgets and trace records |
| Claims validation | Structured quantities checked against evidence; controlled English screening; one claim rewrite before a hard stop |
| Quantitative summary | Rendered from trusted tool evidence and policy; original model draft and grounding verdict retained in the trace |
| CSV CLI | Custom mappings, one-file audits, batch audits with per-file PDF exports, and offline review of saved runs |
| PDF reporting | Phone-readable management PDF with section bookmarks, labelled subgroup rates, TPR/FPR charts, and a responsive HTML companion |
| Report branding | Optional organization name and logo in the PDF and HTML, configured in [report branding](docs/pdf-reporting.md#organization-branding) |
| Web interface | Streamlit audit and demo, editable column mapping, and draft PDF download |
| Monitoring | Six-batch drift and subgroup trends, plus MLflow audit and evaluation metrics in local Compose |
| Containers | App image and local Compose stack with persistent MLflow storage |
| Public deployment | Render beta in statistical mode with automatic deploys configured after successful GitHub checks |
| Hosted tracking | Render audit runs verified with Supabase PostgreSQL and a private artifact bucket. See the [deployment guide](docs/deployment.md). |

The selected provider is **OpenAI**, using `gpt-4.1-mini` in the recorded live
runs; the original brief names Gemini. The provider/model configuration remains
separate from the audit engine. Python tools compute quantitative results, and
only aggregate profiles and tool outputs reach the language model.

The registry declares nine tool interfaces. The agent selects the six computation
tools; structured drafting and mandatory claim validation are controlled by
Python. Standalone drafting and PDF rendering retain injectable backend interfaces.

### Latest verification

| Evidence | Confirmed result |
|---|---|
| Public demo acceptance, November 26 | An external tester ran the audit and downloaded the A4 PDF on a phone in under one minute without assistance. |
| Hosted monitoring, December 3 | Demo and synthetic upload each saved their PDF, results, and trace. The drift simulation progressed from green to amber to red. |
| Local quality checks, December 7 | Ruff and **1,259 tests** passed. |
| CLI batch integration, December 7 | Two synthetic CSVs produced branded PDF/HTML reports through a local Responses API fixture. The invalid CSV was rejected before provider access. The configured OpenAI connection was unavailable during this check. |

Sources include the [deployment verification](docs/deployment.md#week-6-hosted-verification)
and the earlier [live audit record](docs/week3-agent-verification.md).

## Evaluation Scorecard

**Approved live evaluation, November 19, 2026.** The 12 scenarios used
`gpt-4.1-mini` for 10 completed audits and included two expected input refusals.

| Check | Result |
|---|---:|
| Executed tool selection matched the expected plan | 10/10 audits |
| Fixture-backed numeric checks | 176/176 passed |
| Schema validity, suppression, and automated final claim checks | 10/10 passed each check |
| Invalid inputs refused before accessing the provider | 2/2 |
| Completed reports containing unsupported claims in the AI-assisted review | 0/10 |
| Time per completed audit | 16.34 seconds mean (14.56-19.23 seconds) |
| Estimated provider cost per completed audit | USD 0.01112 |

All 10 completed audits used the deterministic planner. Results apply to the
recorded fixture suite and configuration. The
[approved review](docs/reviews/week4-live-review-20261119.md) contains the
per-scenario evidence and sign-off. The workflow runs the deterministic suite
on pull requests and the live suite on pushes to `main` after deterministic
checks, with a configured provider key. See [evaluation and tracking](docs/evaluation-tracking.md).

Run the deterministic suite locally with `python -m evals`.

### Demonstration baseline

LightGBM with 15 leaves, operating threshold **0.145**. Model and threshold
selection used Validation; Test evaluated the fixed model.

| Metric | Validation | Test |
|---|---:|---:|
| Average precision | 0.22211 | 0.21742 |
| ROC-AUC | 0.67157 | 0.66039 |
| F1 at the selected threshold | 0.2822 | 0.2753 |

The [Model Card](docs/model_card.md) records preprocessing, partitions, artifacts,
and interpretation limits. Test and subgroup calibration remain unassessed.

## Scope and Limitations

The launch use case is binary prediction of 30-day hospital readmission.
Reports cover demographic parity, equalized odds, and positive predictive value
(PPV) differences with confidence intervals, component rate tests, and group
suppression and severity policies.

- The audit estimates associations in the supplied data. Human review is
  required for free-text interpretations. Clinical and legal determinations are
  outside the audit's scope.
- Small groups can be suppressed, and some rates are unavailable when their
  denominators are zero. The bootstrap treats stays as independent, including
  in datasets where patients may have repeated stays.
- Baseline calibration was checked on Validation. Test and subgroup calibration
  remain unassessed. The upload-trained demo uses a row-level split and is
  intended for one row per subject.
- The hosted beta runs the statistical path and accepts CSV. XLSX uploads and
  OpenAI-assisted operation on the public deployment remain launch follow-ups.

See [Project Scope](docs/project-scope.md) and
[Methodology](docs/methodology.md) for the audit and statistical assumptions.

## Roadmap

The project brief lists these areas as future work in section 3.5.

| Area | Future work |
|---|---|
| Model coverage | Multiclass and regression models, time-to-event outcomes, and image or text models |
| Mitigation | Bias mitigation or retraining on behalf of the user |
| Interpretation | Causal or root-cause analysis of disparities |
| Clinical data integration | Workflows involving real protected health information, HIPAA business associate agreements, and EHR/FHIR integration |
| Platform | User accounts, multi-tenant storage, billing, and a third-party API |
| Stretch items | Intersectional group analysis, subgroup calibration curves, and bilingual Arabic/English reports |

## OpenAI Configuration

Create `.env` in the repository root with your own key:

```dotenv
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4.1-mini
OPENAI_TIMEOUT_SECONDS=60
```

The default timeout is 60 seconds per provider request. The agent has a separate total budget
of 180 seconds by default, checked between operations. Existing process environment
variables take precedence over `.env`. If a stale session key overrides the file:

```powershell
Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
```

Keep `.env` local and excluded from Git.

## Run a CSV Audit

The bundled demo CSV contains ready-made predictions:

```powershell
python -m healthequity audit data/samples/diabetes_audit_sample.csv
```

Use `python -m healthequity batch first.csv second.csv` to create a separate PDF
and audit record for each valid file in one run. The command continues past
individual file failures and writes a batch summary. See the [CLI guide](docs/cli.md#audit-several-csvs-in-one-batch).

Both CLI audit commands make live OpenAI requests for valid files and consume
API tokens. Default mappings are `outcome`, `prediction`, optional `score`,
and the present columns from `race`, `gender`, `age`, and `payer_code`. For
another de-identified CSV, supply the column mappings as follows.

```powershell
python -m healthequity audit my_export.csv --outcome actual --prediction label --groups cohort region --score risk
```

Labels must be numeric 0/1, with 1 as the positive class. Use `--no-score` to ignore
a score column. The CLI requires supplied predictions in CSV format.

A single audit creates a unique directory under `outputs/agent_runs/`. A batch
creates a summary and separate run directories under `outputs/agent_batches/`.
Each run contains these artifacts when its processing reaches the relevant stage.

| Artifact | Contents |
|---|---|
| `run.json` | Lifecycle, timing, mapping, structural fingerprint, trace ID and any failure |
| `trace.json` | Model/tool history, usage, timing, policy corrections, claim verdicts and summary grounding when reached |
| `findings.json` | Final findings after successful validation |
| `claims_validation.json` | Verdict when claims validation was reached |

The CLI invocation directory ID differs from the agent trace ID; `run.json` links
them. Input/setup failures save a lifecycle record, while agent failures retain
the available failed trace. Output JSON files are written atomically. The default
artifact directory is excluded from Git. See [CLI](docs/cli.md) for exit codes,
storage/interruption limits, and custom output directories.

### Review saved outputs locally

```powershell
python -m healthequity.review_saved --last 5
python -m healthequity.review_saved --last 5 --ground-summary
python -m healthequity.review_saved --last 1 --ground-summary --show-summary
```

Review uses saved aggregate evidence with the current rules, makes no provider
requests, and leaves original artifacts unchanged. Grounding mode previews the
trusted-fact summary after draft validation. Original live status and offline
verdict are reported separately. Runs with no final response or invalid incomplete
findings are unavailable for rechecking.

## Streamlit App

```powershell
python -m streamlit run streamlit_app.py
```

Open the local URL shown in the terminal. In **Audit**, confirm your data are
synthetic or de-identified, then upload a UTF-8 CSV up to 25 MB. Verify the
suggested columns, run the audit, and download the draft PDF. **Demo** runs the
same workflow using the bundled readmission sample. Both paths use the OpenAI
configuration described above. Select **Run locally without OpenAI** to use the
statistical tools directly. The web app also uses them when it cannot connect to
OpenAI and labels the result and PDF as a local statistical audit. Uploaded files
and web PDF downloads are handled in memory.

CSV rows must match the header's field count. Keep the delimiters for empty
fields. Audit and Demo share a rolling limit of five audit attempts every ten
minutes per browser session.

For an upload with outcomes and no mapped predictions, select **Demo model features**
and click **Train demo model and audit**. Choose columns available before the outcome
and omit identifiers. The session trains LightGBM on a stratified 75% row split, then
audits predictions for the held-out 25% at a fixed 0.5 threshold. Use one row per
subject. The results and report identify the demo model and give both split sizes.

### Docker and MLflow

With Docker and Compose running, build and start the local stack:

```powershell
docker compose up --build -d
```

Open the [app](http://localhost:8501) and [MLflow](http://localhost:5000).
The stack reads OpenAI settings from the project `.env` or the current shell.
See `.env.example` for names and defaults. You can select **Run locally without
OpenAI** in the app when running without a key. Set `HEALTHEQUITY_PORT` or
`MLFLOW_PORT` in `.env` if the corresponding host port is in use.

To check experiment and artifact logging with an offline evaluation:

```powershell
docker compose exec app python -m evals --scenario no_gap --mlflow --output-dir /tmp/evaluations
```

The evaluation appears under **agent-evals**. Run **Demo** or audit a synthetic
CSV in the web app to check the **audits** experiment. Each audit with validated
inputs records its column mapping, dataset fingerprint, eligible-group results
and suppression counts in `audit.json`, and tool timings and available agent
telemetry in `trace.json`. An archived PDF is attached when rendering succeeds
and lists suppression reasons and counts without excluded category names. The
bundled demo references the registered baseline's original run. A standalone
app can enable tracking by setting `MLFLOW_TRACKING_URI` in its environment.

Open **Monitoring** to compare the six simulated Diabetes batches. Choose
**Audit operations** in local Compose to review the latest 100 audit runs and
up to 50 evaluation suites from the connected MLflow store. Agent validity and
validator rates use the runs with a recorded verdict. Tool retries count a
subsequent execution of a tool after an error within the same agent run. The
evaluation view keeps live and offline suites separate.

Standalone deployments can enable **Audit operations** with
`HEALTHEQUITY_SHOW_MLFLOW_MONITORING=1` alongside `MLFLOW_TRACKING_URI` on a
local or otherwise access-controlled app. Public monitoring displays the
bundled simulation. See the [drift simulation guide](docs/drift-simulation.md)
to regenerate the history from the saved baseline.

Stop the services with `docker compose down`. A named volume retains the MLflow
database and artifacts across restarts. The build only includes the runtime code
and bundled demo sample. Credentials are passed at runtime.

If an older build reports `unable to open database file`, repair the ownership of
the existing MLflow volume and restart the stack:

```powershell
docker compose run --rm --no-deps --user 0 --entrypoint chown mlflow app:app /var/lib/mlflow
docker compose up --build -d
```

For the hosted beta, see the [deployment guide](docs/deployment.md).

## Explore the Data

Open `notebooks/exploration.ipynb` in VS Code with the Python and Jupyter extensions installed. Select the project’s `.venv` as the notebook kernel.

The dataset is located at:

```text
data/diabetic_data.csv
```

Relative paths are resolved from the notebook kernel’s working directory. Confirm that the loading path matches that directory before running all cells.

The target is defined as:

- `1`: Readmission within fewer than 30 days (`<30`).
- `0`: No recorded readmission (`NO`) or readmission after more than 30 days (`>30`).

Each row represents a hospital stay. All stays for a patient are kept in one
partition to prevent patient overlap between Train, Validation, and Test.

Run notebooks/exploration.ipynb to generate the patient partitions, then
notebooks/model_development.ipynb to train, compare, evaluate, and save the
baseline. The latter exports data/samples/diabetes_audit_sample.csv and its
metadata JSON. The sample contains outcomes, predictions, scores, race, gender,
age bands, and payer codes; no patient or encounter identifiers are included.

The selected model is registered locally as healthequity-readmission-baseline,
Version 1. Model files and the MLflow database are excluded from Git and must be
regenerated on a fresh clone. Apply the saved preprocessing configuration before
using the model for prediction.

## Deterministic Fairness Engine

The `fairness/` package contains:

- `metrics.py`: per-group count, base rate, selection rate, TPR, FPR, PPV,
  optional AUROC, reference comparisons, and maximum pairwise gaps.
- `stats.py`: pooled two-proportion z-tests, multi-group chi-square tests,
  Fisher tests for sparse tables, and percentile bootstrap intervals
  (1,000 resamples and seed 42 by default).
- `policy.py`: eligibility checks, filtering with suppression reasons, and
  severity classification using `config.yaml`.
- `scenarios.py`: exact confusion-count fixtures and seeded scenarios with
  planted selection-rate, TPR, or PPV gaps from 0 to 0.50 in steps of 0.01.

Before computing gaps, tests, or bootstrap intervals, call
`filter_reportable_groups` separately for each attribute on the original dataset.
By default, a group needs at least 50 stays and 10 actual positive outcomes.
Retain the eligibility table so excluded groups and their reasons remain visible.
Missing values form a separate group, distinct from a literal category named
`Missing`. If fewer than two groups remain, report the comparison as unavailable
instead of calling the analysis functions on empty or single-group data.

Undefined rates remain unavailable, not zero. The default severity policy labels
an observed gap above 0.10 with a confidence-interval lower bound above zero as
`substantial`; otherwise a gap above 0.05 is `watch`. Severity is a reporting
convention, separate from statistical significance. The rate-test helpers do not
produce a combined equalized-odds p-value. The bootstrap assumes independent
stays; repeated stays from one patient are a documented limitation.

See [Methodology](docs/methodology.md) for formulas, test-selection rules, and
interpretation limits. The [12-scenario evaluation suite](docs/week4-evaluation-scenarios.md)
uses synthetic fixtures and two realistic Diabetes slices.

## Quality Checks

Install the development requirements, which include the application dependencies.

```powershell
python -m pip install -r requirements-dev.txt
```

Run linting:

```powershell
python -m ruff check .
```

Run all offline tests:

```powershell
python -m pytest -q
```

Measure coverage for the application, fairness engine, and CLI:

```powershell
python -m pytest --cov=app --cov=fairness --cov=healthequity --cov-report=term-missing
```

Check dependency compatibility:

```powershell
python -m pip check
```

The standard test suite uses scripted responses or injected clients for
provider tests. GitHub Actions and pre-commit run Ruff and tests with coverage
for `app`, `fairness`, and `healthequity`. See
[GitHub Actions](https://github.com/AhmadAssi1/healthequity-agent/actions) for the
latest checks.

GitHub Actions also uses `pip-audit` to scan the pinned direct Python dependencies
and their resolved transitive dependencies for known vulnerabilities.

With the project environment active, enable and run local commit checks:

```powershell
python -m pre_commit install
python -m pre_commit run --all-files
```

Gitleaks scans staged changes for hardcoded credentials before each commit and
redacts detected values in its output. Run `python -m pre_commit run gitleaks`
to check only the changes currently staged.

## Project Structure

- `app/`: Agent/provider adapters, typed contracts, profiling, plan/policy guards,
  claims validation, summary grounding, data helpers, and the Streamlit interface.
- `healthequity/`: CSV audit CLI, artifact persistence, and offline saved-run review.
- `fairness/`: Deterministic metrics, statistics, policies, and scenario generation.
- `evals/`: Twelve known-answer scenarios, offline/live runner, and failure-sensitive scorecards.
- `config.yaml`: Group eligibility and severity thresholds.
- `data/`: Source dataset, identifier mappings, and the demo audit sample.
- `docs/`: Scope, data/model cards, implementation decisions, and methodology.
- `notebooks/`: Exploration, baseline development, and fairness verification.
- `test/`: Automated tests.
- `outputs/agent_runs/`: Local audit artifacts, excluded from Git.
- `.github/workflows/`: Continuous integration workflow.

## Documentation

- [Deployment Guide](docs/deployment.md)
- [Project Scope](docs/project-scope.md)
- [Data Card](docs/data_card.md)
- [Model Card](docs/model_card.md)
- [Data Contract](docs/data-contract.md)
- [Methodology](docs/methodology.md)
- [Analysis Guardrails](docs/analysis-guardrails.md)
- [Tool Interfaces](docs/tool-interfaces.md)
- [Claims Validation](docs/claims-validation.md)
- [CLI](docs/cli.md)
- [Agent Protocol](docs/agent-protocol.md)
- [Live Verification Record](docs/week3-agent-verification.md)
- [Week 4 Evaluation Scenarios](docs/week4-evaluation-scenarios.md)
- [Week 4 Evaluation Runner](docs/week4-evaluation.md)
- [Evaluation Automation and MLflow Tracking](docs/evaluation-tracking.md)
- [Drift Simulation](docs/drift-simulation.md)
- [Draft PDF Reporting](docs/pdf-reporting.md)
- [Hospital Readmission Case Study](docs/case-studies/HealthEquity_Readmission_Case_Study.pdf)
- [Implementation Decisions - baseline review](docs/implementation-decisions.md)

## Data Source

Diabetes 130-US Hospitals for Years 1999–2008, from the UCI Machine Learning Repository.

## Secrets

Keep credentials in a local `.env` file. The file is excluded from Git. Never commit API keys or other secrets.
