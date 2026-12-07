# Oral Cancer Screening — Firebase frontend + Render gateway + Kaggle GPU

Web deployment for the two DenseNet201 classifiers in
`notebookef6c2b0ab5 (6).ipynb` (Histopathology and SMART-OM, separate models,
GeM pooling, 384 px letterbox input).

You upload an image in the browser, a small Render service packages it into a
Kaggle notebook and pushes it to **your** Kaggle account, Kaggle starts a GPU
for that one run, and the result comes back to the page.

## Why this shape

Kaggle is the only place the GPU exists, and Kaggle kernels cannot be called
like a web API. So the gateway drives the Kaggle API per request:

```
Browser (Firebase Hosting, static)
   │  POST /api/predict  (image + mode)
   ▼
Render FastAPI gateway ──► writes notebook with the image embedded as base64
   │                      kaggle kernels push  ──► Kaggle GPU session starts
   │                      kaggle kernels status (poll every 10 s)
   │                      kaggle kernels output ──► result.json
   ▼
Browser polls GET /api/jobs/{id} until status = done
```

**No GPU is ever idle.** There is no always-on endpoint holding a session:
a GPU session exists only for the 1–4 minutes a prediction needs, and Kaggle
kills it as soon as the notebook finishes. A serial queue (one run at a time)
plus a per-IP rate limit stops accidental bursts from eating your quota.

Note that Kaggle quota is measured in GPU-hours, and each run also includes
session start-up time, so expect roughly 2–4 minutes of quota per prediction.

## Layout

```
backend/                     Render web service
  app.py                     FastAPI: /health, /api/config, /api/predict, /api/jobs/{id}
  jobs.py                    serial queue, stage reporting, failure handling
  kaggle_runner.py           kaggle client wrapper (push / status / output)
  kernel_builder.py          generates the disposable inference notebook
  kernel_payload/inference_cell.py   the code that runs on the Kaggle GPU
  config.py                  env-var configuration
  requirements.txt
  .env.example
frontend/                    Firebase Hosting (no build step)
  public/index.html, styles.css, app.js, config.js
  firebase.json, .firebaserc
scripts/
  upload_weights.py          checkpoints -> private Kaggle dataset
  check_setup.py             verifies credentials, dataset and kernel
render.yaml                  Render blueprint for the backend
```

## One-time setup

### 1. Kaggle credentials

1. kaggle.com → your avatar → **Settings** → **API** → **Create New Token**.
   This downloads `kaggle.json` with `username` and `key`.
2. Make sure your account has **phone verification** (Settings → Phone
   verification). Kaggle refuses GPU runs for unverified accounts with a 403.
3. Create `backend/.env` from the example and fill it in:

```bash
cp backend/.env.example backend/.env
```

### 2. Publish the checkpoints as a private Kaggle dataset

The inference kernel runs with internet disabled, so the two `.pth` files must
be attached to it as a dataset. Download them from the notebook output panel
of your training run, then:

```bash
python -m venv .venv
.venv/Scripts/activate         # Windows;  source .venv/bin/activate  elsewhere
pip install kaggle

python scripts/upload_weights.py --weights-dir "C:/path/to/output"
```

The script stages `best_histo_densenet201_no_aug.pth` and
`best_smartom_densenet201_no_aug.pth`, creates the dataset, waits until Kaggle
finishes processing it, and prints the `KAGGLE_WEIGHTS_DATASET` value to paste
into `backend/.env` / Render.

### 3. Set the decision thresholds

Your notebook tunes a threshold per model and prints `HISTO_BEST_THRESHOLD` and
`SMART_BEST_THRESHOLD` (also saved to `*_threshold_search.csv`). Inference must
use the same values, otherwise the probabilities are correct but the
cancer / non-cancer decision is wrong. Set them as `HISTO_THRESHOLD` and
`SMARTOM_THRESHOLD` (defaults are `0.5`).

The values are checkpoint-specific: a model trained by a different run needs
that run's thresholds. The same applies to `SMARTOM_UNSHARP` - the notebook's
SMART-OM pipeline ends with a mild unsharp mask, so checkpoints trained without
that step must be served with `SMARTOM_UNSHARP=0`.

### 4. Verify

```bash
python scripts/check_setup.py
```

It authenticates, checks the weights dataset, and reports whether the kernel
exists yet (the first prediction creates it).

### 5. Deploy the backend to Render

Either use the blueprint (`render.yaml`): Render Dashboard → **New** →
**Blueprint** → pick this repo. Or create a Web Service manually:

| Setting | Value |
| --- | --- |
| Root directory | `backend` |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn app:app --host 0.0.0.0 --port $PORT` |
| Health check path | `/health` |
| Plan | Free |

Environment variables:

| Variable | Required | Meaning |
| --- | --- | --- |
| `KAGGLE_USERNAME` | yes | from `kaggle.json` |
| `KAGGLE_KEY` | yes | from `kaggle.json` (or use `KAGGLE_API_TOKEN` for `KGAT_` tokens) |
| `KAGGLE_WEIGHTS_DATASET` | yes | `owner/oral-cancer-densenet201-weights` |
| `HISTO_THRESHOLD` / `SMARTOM_THRESHOLD` | yes | tuned thresholds |
| `SMARTOM_UNSHARP` | no | `1` = notebook pipeline; `0` = checkpoints trained without it |
| `KAGGLE_KERNEL_SLUG` | no | default `oral-cancer-densenet201-inference` |
| `KAGGLE_ACCELERATOR` | no | e.g. `NvidiaTeslaT4`; empty = Kaggle default GPU |
| `HISTO_WEIGHTS_FILE` / `SMARTOM_WEIGHTS_FILE` | no | checkpoint file names |
| `ALLOWED_ORIGINS` | recommended | `https://<project>.web.app,https://<project>.firebaseapp.com` |
| `API_KEY` | optional | if set, the browser must send `X-API-Key` |
| `RATE_LIMIT_PER_HOUR` | no | per-IP analyses per hour (default 12) |
| `MAX_PENDING_JOBS` | no | queue depth before 429 (default 3) |
| `JOB_TIMEOUT_SECONDS` | no | give up waiting for Kaggle (default 900) |

Check `GET /health` returns `"ready": true`. If it lists `missing_config`, the
named variables are absent.

### 6. Deploy the frontend to Firebase

Already deployed to Firebase project **`oral-cancer-densenet201`**
(set in `frontend/.firebaserc`):

- https://oral-cancer-densenet201.web.app
- https://oral-cancer-densenet201.firebaseapp.com

`API_BASE` in `frontend/public/config.js` currently points at
`https://oral-cancer-gateway.onrender.com`, which is the URL Render assigns to
the blueprint service of that name. **Until the Render service is live the site
loads but reports that it cannot reach the API.** If Render gives the service a
different URL, either edit `config.js` and redeploy, or test without a redeploy:

```
https://oral-cancer-densenet201.web.app/?api=https://your-service.onrender.com
```

To redeploy after editing `config.js`:

```bash
npm install -g firebase-tools
firebase login
cd frontend
firebase deploy --only hosting
```

## Local testing

```bash
cd backend
pip install -r requirements.txt
uvicorn app:app --port 8000
```

Then serve `frontend/public` (or run `firebase emulators:start --only hosting`)
and open it with `?api=http://localhost:8000` — the query parameter overrides
`API_BASE`, which avoids editing `config.js` for every test.

## What a request costs and how long it takes

| Stage | Typical time |
| --- | --- |
| Upload + notebook generation | < 1 s |
| `kernels push` accepted | 2–5 s |
| Kaggle queue + GPU session start | 40–120 s |
| Model load + inference (both models) | 10–25 s |
| Output download | 3–10 s |

If someone else's job is running, the new one waits in the queue (the page
shows "Waiting for the GPU slot"). That is deliberate: Kaggle allows one run
per kernel, and serialising protects the quota.

## Operational notes

- **Render free tier sleeps** after ~15 min of inactivity; the first request
  then takes ~50 s. The status pill shows "Waking backend…".
- **Jobs live in memory.** A Render restart (sleep, deploy, crash) loses
  in-flight jobs; the page then reports "This job is gone". Re-submit — the
  Kaggle run itself is unaffected and stays visible in your Kaggle account.
- **The kernel is overwritten per request.** Each prediction creates a new
  version of one private kernel, so your Kaggle "Your work" list stays at a
  single entry. Versions accumulate; delete them occasionally if you care.
- **The image is embedded in the notebook** as base64, so no dataset upload is
  needed per request. The browser downscales to 1024 px and the backend
  rejects payloads above `MAX_NOTEBOOK_PAYLOAD_BYTES` (1.2 MB of base64).
- **Preprocessing must match training**: letterbox resize to 384 px + ImageNet
  normalisation, and the SMART-OM-only gray-world + CLAHE + unsharp pipeline.
  Both live in `backend/kernel_payload/inference_cell.py`; change the model
  architecture or preprocessing there and in the training notebook together.
- **Protect the endpoint.** Anyone who finds the URL can spend your quota. Set
  `API_KEY`, restrict `ALLOWED_ORIGINS`, and keep `RATE_LIMIT_PER_HOUR` low.
  `config.js` is public, so treat `API_KEY` as a speed bump, not a secret.

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `/health` shows `missing_config` | Set the listed variables on Render |
| 403 from Kaggle | Account not phone/identity verified |
| "Kaggle GPU slot is still busy" | A previous run has not finished; retry shortly |
| `Checkpoint does not match DenseNet201Classifier` | Uploaded `.pth` is from a different architecture version |
| `... was not found under /kaggle/input` | Dataset not attached or file names differ from `*_WEIGHTS_FILE` |
| Result arrives but every prediction is the same class | Thresholds not set to your tuned values |
| 429 "Rate limit reached" | `RATE_LIMIT_PER_HOUR` (per IP) |
| 503 "gateway is not configured yet" | Missing env vars, see `/health` |

## Disclaimer

Research demonstration only. Not a medical device, not validated for clinical
use, and no substitute for examination and biopsy by a qualified clinician.
