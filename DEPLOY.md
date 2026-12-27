# Deploy the Seva Recipient Forecast app

## Architecture

- GitHub stores application code and the pretrained model artifact.
- Render runs the Flask application.
- PostgreSQL stores normalized recipient visit history and compact recipient state.
- The application password protects all dashboard and recipient-data routes.

GitHub Pages cannot run the Python model. Keep the custom domain attached to the Render web service, not GitHub Pages.

## Render service settings

The service root directory must be:

    Recipient-Prediction-Model-V2-Fast

Use:

- Runtime: Python 3
- Build command: pip install -r requirements.txt
- Start command: gunicorn webapp:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 180 --max-requests 200 --max-requests-jitter 20
- Health check path: /health

## Required environment variables

Set these in Render → your web service → Environment:

| Variable | Value |
|---|---|
| SECRET_KEY | A long random secret. Render can generate one. |
| APP_PASSWORD | A strong password used to sign in to the dashboard. |
| DATABASE_URL | PostgreSQL connection string. Prefer the provider's private/internal URL when available. |

Never commit these values to GitHub or send them in chat.

The included render.yaml declares these variables for Blueprint-based deployments. Existing services may need the variables added manually in the Render dashboard.

## Database choice and durability

The app expects PostgreSQL through DATABASE_URL. A persistent database is required for incremental updates. Do not use Render's Free Postgres for recipient history that must be retained: Free databases expire after 30 days and do not include backups. Use a paid database plan with backups, or another managed PostgreSQL provider with a retention/backup policy you have reviewed.

Keep the database in the same region as the Render web service when possible. Restrict database access to the app where the provider supports private networking or IP allowlists.

## First-time setup

1. Add SECRET_KEY, APP_PASSWORD, and DATABASE_URL in Render.
2. Redeploy the web service.
3. Open the Render URL and sign in using APP_PASSWORD.
4. On the dashboard, upload the cumulative/lifetime Guest Visit export once under “Initialize recipient history”.
5. The app normalizes the visit rows, infers the historical core-drive calendar, and creates recipient state.
6. Check the dashboard counts before proceeding.

Initialization is intentionally one-time. If the baseline file is wrong, do not upload it repeatedly; correct the baseline through a controlled database reset/reinitialization process.

## Normal operation after initialization

After each completed drive:

1. Export that drive's Guest Visit CSV.
2. Upload only that drive's Guest Visit CSV under “Append a completed drive”.
3. Select the actual drive date and position (Drive 1 or Drive 2).
4. The app updates all existing recipients' drive opportunities and attendance state, adds newly observed recipients, and records the drive.
5. Generate a forecast for the next drive without uploading a CSV.

A drive date can only be imported once. Re-uploading an already-imported date is rejected to prevent double-counting.

Special-drive overlays are assigned from the configured calendar:
- April Drive 1: Toy Drive
- July Drive 2: Backpack Drive + TEFAP
- November Drive 2: Thanksgiving Drive + TEFAP
- December Drive 2: Christmas Drive + TEFAP

## Privacy

The database stores Guest IDs, visit dates, household counts, homelessness indicator, and derived recipient state. These are sensitive recipient-level records even though names and street addresses are not part of the model.

- Keep the GitHub repository free of real Guest Visit exports.
- Keep DATABASE_URL, APP_PASSWORD, and SECRET_KEY in Render environment settings only.
- Restrict dashboard access to authorized Seva staff.
- Use a managed database with backups and access controls.
- Do not expose database credentials or recipient exports in screenshots, logs, or issue reports.

The app processes uploaded CSV files in memory and writes normalized records to PostgreSQL only when the user initializes history or imports a drive.

## Temporary mode without PostgreSQL

If DATABASE_URL is not configured, the dashboard can still score a forecast by uploading the cumulative/lifetime export each time. That mode does not retain history between requests and cannot use incremental updates.


## Large CSV uploads

The web app has a 100 MB request limit. CSV parsing uses 50,000-row chunks and a temporary SQLite staging database to deduplicate Visit IDs and recipient/date records on disk. The temporary staging file is deleted after parsing; only the reduced visit table is retained for model processing. This reduces peak memory use but does not remove all memory requirements for downstream history reconstruction or model training. Test larger exports on the deployed Render instance before relying on the 100 MB limit.

## Experimental total attendance planning (opt-in)

The existing returning-recipient dashboard continues to work unchanged. The separate /planning page is disabled by default. It compares a contextual ensemble with the unified reference model, records one forecast per future drive in private PostgreSQL, and shows observed attendance and planning shortfalls after imports. No live training occurs in a web request.

### Before enabling

1. Confirm the private database has the latest completed drive imported. Confirm all core dates and positions in config/drive_calendar_overrides.csv (or a separate trusted private calendar override path). Incremental drive imports contribute their recorded dates and positions automatically. Unregistered later drive-weekday visits and inferred calendars stop planning.
2. On a trusted private training machine with the same scikit-learn version as Render, install requirements and train a model **outside the Git checkout**. For the existing database, use the administrator's authorized private connection and the same schedule as the app:

   ```bash
   OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m seva_model.planning \
     --from-db \
     --calendar-overrides config/drive_calendar_overrides.csv \
     --calibration "/private/total_accuracy_drives.csv" \
     --output "/private/models/planning-2026-12-21.joblib"
   ```

   Alternatively pass --data "/private/latest-lifetime-export.csv" instead of --from-db, with complete confirmed drive overrides matching the saved private history. --calibration is optional: without historical errors, the forecast begins with zero bias adjustment and a 30-household minimum contingency. The calibration file is the private aggregate output of the research CLI, not a public download. Do not copy recipient exports, fitted models, drive-level outputs, or credentials to GitHub. The CLI refuses to overwrite or create artifacts within the Git checkout.
3. Install the trusted output file on the private Render host (e.g. an authorized persistent-disk directory or a separately managed private model delivery mechanism). Do not use a public model URL or upload an untrusted joblib. Set **SEVA_PLANNING_MODEL_PATH** to the private local file path and **SEVA_EXPERIMENTAL_PLANNING=true**; optionally SEVA_PLANNING_CALENDAR_PATH to the same trusted override file used for training. The flag defaults off. Render hosting permissions and persistence must be confirmed; no particular plan or private transfer mechanism is assumed.
4. Test with synthetic history first on a private staging instance. Verify login, upcoming-only recording, duplicate protection, later actual counts and fallback. Before any real forecast, confirm the training cutoff and latest import.

After each completed distribution, use the original dashboard's import form. Retrain the private artifact against the updated snapshot and point the app at the new file. Planning fails closed rather than scoring from a stale model. A changing model artifact retains a fixed candidate algorithm; the prospective ledger stores the model version, training snapshot fingerprint, issue timestamp and aggregate forecast. The first forecast per date remains immutable through normal application actions; staff cannot overwrite it from the dashboard. Actual attendance is joined from imported completed drives. Conflicting positions must be corrected through a separately controlled process.

The reserve uses the higher empirical 90th percentile of historical/prospective positive shortfalls (at least 12 records), rounded up to five households, with a default minimum of 30. Staff may increase that minimum. It is a provisional planning rule, not a validated prediction interval. Use the dashboard to prepare sufficient food and staffing, never to cap attendance or restrict food eligibility. The prior development results were repeatedly inspected; prospective metrics, not those historical values, determine future model promotion.

Disable the flag to roll back the planning interface without deleting private forecast records or affecting the existing returning-recipient forecast.

## Candidate v2 — private Render rollout and prospective validation

The candidate is the fixed dynamic-state + growth-adjusted first-observed + unemployment specification (30-day extra release buffer). Historical pooled MAE 29.724, 2026 MAE 31.393, 46 drives. Not yet prospectively validated. It is separate from the existing returning-recipient forecast. The bounded-memory cohort engine reproduces all 46 archived raw forecasts within 1e-7; no household training table or fitted candidate model is required at runtime.

### Deployment checklist

1. Wait for the PR checks to pass. Review and merge the PR; deploy the reviewed commit to the existing Render Python service. Keep the existing root directory `Recipient-Prediction-Model-V2-Fast`, build command and gunicorn start command in this document. Preserve `APP_PASSWORD`, `SECRET_KEY` and `DATABASE_URL`; do not rotate or expose them. No new database or paid disk is needed if the existing persistent private PostgreSQL is available. Do not downgrade or replace an existing database.
2. On a private staging instance, or the authorized existing authenticated service with a rollback plan, set `SEVA_CANDIDATE_V2_ENABLED=true`. (Legacy `SEVA_CANDIDATE_V2_PREVIEW=true` is an alias.) Leave `SEVA_CANDIDATE_V2_RECORD` false/unset until setup and preview succeed. Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` to avoid excessive worker concurrency. Keep gunicorn one worker; confirm host memory and response time before increasing load.
3. Sign in to the existing site. Confirm the normalized history is initialized and every completed drive through December 19, 2026 is imported; use the original import form for missing recent drives. Do not reset or repopulate an initialized database. Verified calendar includes the Christmas date; all incoming drive dates/positions must be confirmed independently.
4. Open `/candidate-v2`. Upload the original private `Seva_Candidate_V2_Private_Calibration.csv` provided separately. Do not edit or publish it. The server checks the exact archive digest, 46 dates, observed totals, positions, and prior-error formula, then stores only the private aggregate seed in `candidate_setup` once. The original raw visit export and per-drive forecasts never enter GitHub. No filesystem secret or paid disk is required.
5. Select an upcoming confirmed date, confirm history, preview the forecast. Verify expected count, component estimates, reserve, history cutoff, and unemployment source month. This is not a recorded forecast.
6. Enable `SEVA_CANDIDATE_V2_RECORD=true` only after the staging smoke test succeeds. Record the first genuine future distribution using the selected actual schedule, not a test date. The separate `candidate_forecasts` ledger saves one immutable forecast per version/date and records issuance time and snapshot. Never record a historical or fictional drive on the production service. After each real completed drive, use the existing CSV import; the dashboard automatically reconciles attendance and computes prospective MAE, bias, and capacity shortfalls. The next date still requires staff confirmation: don't assume the schedule.
7. The bundled county economics CSV is a public current-vintage snapshot; latest data may become stale. Refresh the public series from verified source release logs (or set `SEVA_V2_ECONOMICS_PATH` to an administrator-managed public CSV) before relying on later forecasts. No new data is fetched automatically; the 30-day buffer is evaluated at the actual issuance date. Historical development metrics are not independent validation.

Rollback: disable both candidate flags to hide the page and stop candidate recording; retain the immutable database records and the original `/forecast` route. Do not delete private data. The current model and auth remain unchanged. The reserve is a provisional preparation target, not a validated coverage interval or eligibility restriction.
