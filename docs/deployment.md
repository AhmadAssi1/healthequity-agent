# Deploy the public demo

Render builds the same Dockerfile used by the local Compose stack. The public
beta uses the statistical engine for the bundled demo and for synthetic or
de-identified CSV uploads. Both paths provide the web report and A4 PDF. The
local Compose stack also supports OpenAI-assisted audits and MLflow tracking.

## Connect Render to GitHub

1. Sign in to [Render](https://dashboard.render.com/) with GitHub and grant Render
   access to the `AhmadAssi1/healthequity-agent` repository.
2. Select **New → Blueprint**, choose the repository and its `main` branch, and
   apply the settings from `render.yaml`. The Blueprint uses the Free instance
   plan and enables automatic deployments after CI checks pass.
3. Wait for the first deployment to become live. Open the service URL and check
   `/_stcore/health`. On **Demo**, click **Run demo audit** and open the downloaded
   A4 PDF. Try **Audit** with a synthetic CSV as well. Ask someone outside the
   project to run the demo and download its PDF within five minutes.

The Free instance has 512 MB of memory and can go to sleep when idle. The first
visit after a period of inactivity may need to wait for the service to start.

## Connect a persistent MLflow store

Use a private MLflow tracking service with durable run and artifact storage and
an HTTPS endpoint. The Render Free service has an ephemeral filesystem. A
private DagsHub project can provide both stores for the non-commercial demo.
Create a dedicated project and use a credential with write access to that
project. Keep the tracking project's visibility private.

| Render environment variable | Value |
| --- | --- |
| `MLFLOW_TRACKING_URI` | Private HTTPS tracking endpoint. For DagsHub, use `https://dagshub.com/<account>/<project>.mlflow`. |
| `MLFLOW_TRACKING_USERNAME` | Tracking service username |
| `MLFLOW_TRACKING_PASSWORD` | Tracking service access token or password |

Set these values in the existing Render service's **Environment** settings.
Render skips new `sync: false` entries in an existing Blueprint. The public
Monitoring page displays the bundled drift simulation. Review hosted audit
records in the authenticated MLflow interface.

After the deployment reaches **Live**, run **Demo** and **Audit** with a
synthetic CSV. Verify both runs in the `audits` experiment with `audit.json`,
`trace.json`, and `audit.pdf`. The hosted upload screen discloses that aggregate
reports and execution metrics are stored. See the [DagsHub MLflow guide](
https://dagshub.com/docs/integration_guide/mlflow_tracking/) for authentication
and artifact storage.

## Week 5 external test

On November 26, 2026, Ahmad confirmed that a tester outside the project opened
the [public demo](https://healthequity-agent.onrender.com/demo) on a phone, ran the
audit, and downloaded the A4 PDF without assistance. The full test took less
than one minute and met the five-minute benchmark.

On November 25, 2026, Ahmad tested the public **Audit** page with a sample CSV
and confirmed that the audit report downloaded successfully.

[Render Blueprints](https://render.com/docs/blueprint-spec) ·
[Free instance limits](https://render.com/docs/free)
