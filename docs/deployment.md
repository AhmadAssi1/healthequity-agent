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

Use a dedicated Supabase project to store MLflow run metadata in PostgreSQL
and attachments in a private S3-compatible bucket. The public app connects
directly to both from Render. This works on the Free plans within their
quotas. Supabase can pause a Free project after a week of low activity.

1. Create a Free project dedicated to HealthEquity. Turn off **Enable Data
   API** in the Supabase **Data API** integration settings. MLflow accesses
   PostgreSQL directly.
2. In Supabase **Storage**, create a private bucket named
   `healthequity-artifacts`. Enable the S3 protocol, create an S3 access key,
   and copy the endpoint and region shown in **Storage > S3**.
3. Copy the **Session pooler** connection string from **Connect**. Download
   the database CA certificate from **Database > Settings** and add it to
   Render as a secret file named `supabase-ca.crt`.
4. Set the following values in **Environment** for the existing Render
   service. Replace the PostgreSQL password placeholder with the URL-encoded
   password. Append the listed connection options after `?` (or after `&`
   if the copied URL already has connection options).

| Render environment variable | Value |
| --- | --- |
| `MLFLOW_TRACKING_URI` | Session pooler URL with `sslmode=verify-full&sslrootcert=/etc/secrets/supabase-ca.crt&connect_timeout=10` |
| `HEALTHEQUITY_MLFLOW_ARTIFACT_ROOT` | `s3://healthequity-artifacts/audits` |
| `MLFLOW_S3_ENDPOINT_URL` | Supabase Storage S3 endpoint |
| `AWS_DEFAULT_REGION` | Supabase Storage region |
| `AWS_ACCESS_KEY_ID` | Supabase S3 access key ID |
| `AWS_SECRET_ACCESS_KEY` | Supabase S3 secret access key |

The application selects its bundled `psycopg2` driver when a Session pooler URL
starts with `postgresql://`. URLs that specify a driver retain that driver.

Set `MLFLOW_BOTO_CLIENT_ADDRESSING_STYLE=path` in the Render service if it
does not sync from the Blueprint. The public Monitoring page shows the bundled
drift simulation. A private HTTPS MLflow tracking server also works with its
tracking URI and server authentication variables.

After the deployment reaches **Live**, run **Demo** and **Audit** with a
synthetic CSV. Verify both runs in the `audits` experiment with `audit.json`,
`trace.json`, and `audit.pdf`. The Supabase dashboard provides the run rows in
PostgreSQL and the files in the private Storage bucket. The hosted upload
screen discloses that aggregate reports and execution metrics are stored.

## Week 5 external test

On November 26, 2026, Ahmad confirmed that a tester outside the project opened
the [public demo](https://healthequity-agent.onrender.com/demo) on a phone, ran the
audit, and downloaded the A4 PDF without assistance. The full test took less
than one minute and met the five-minute benchmark.

On November 25, 2026, Ahmad tested the public **Audit** page with a sample CSV
and confirmed that the audit report downloaded successfully.

## Week 6 hosted verification

On December 3, 2026, Ahmad verified audit tracking and drift alerts on the
public Render deployment.

| Check | Observed result |
| --- | --- |
| Demo audit | The bundled demo completed and saved `audit.json`, `audit.pdf`, and `trace.json` to the private Supabase bucket. |
| CSV upload | A 200-row synthetic CSV with outcomes, predictions, scores, and age groups produced a separate audit run with the same three files. Its `audit.json` recorded `source: upload`, `mode: statistical`, and `row_count: 200`. |
| Monitoring | The six simulated batches showed green for months 01–03, amber for month 04, and red for months 05–06. The race equalized odds gap changed by 6.64 percentage points in month 04 and 20.46 in month 05. Age PSI reached 0.3775 in month 06. |

Both runs had their own folder under
`healthequity-artifacts/audits/<run-id>/artifacts/`. The
[drift simulation guide](drift-simulation.md) explains how the monitoring
batches were constructed.

[Render Blueprints](https://render.com/docs/blueprint-spec) ·
[Free instance limits](https://render.com/docs/free)
