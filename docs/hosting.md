# Hosted intake, Drive and Colab

The Flask entry point is `app.py`. The hosted app stores original photo chunks, crop evidence and completed reviews in private object storage: a Cloudflare R2 bucket on Google Cloud Run (the current host), or Vercel Blob on the original Vercel deployment. Both keep the same keys, so records move between them unchanged. Lot and inspection IDs are stable. It accepts JPEG, PNG and WebP up to 16 MiB in 1 MiB requests. Staff request accounts at `/signup`. The operator account (`roaster`) is the built-in admin that approves them and sets each role at `/admin/users` (see the README for viewer, inspector and admin rights). Accounts and decisions are stored as private, append-only records under `users/`. Keep the operator password within the roastery. The local SQLite CLI remains available for offline collection. Existing local SQLite records require a separate migration if they are needed online.

## Why the app moved off Vercel

Vercel's Hobby plan allows 2,000 Blob *advanced* operations (put, list, copy) a month and blocks the store for 30 days once they run out. Every page of the register lists keys, and every upload part, login attempt and review writes one, so a single pilot exhausts that within days. Hobby is also for non-commercial use only. The free tiers the app now uses:

| | Free each month | Notes |
|---|---|---|
| Google Cloud Run (compute) | 2 million requests, 180,000 vCPU-seconds, 360,000 GiB-seconds | Scales to zero; a cold start takes a few seconds. Sign-up needs a payment method, but use under these amounts is not billed. |
| Cloudflare R2 (storage) | 10 GB, 1 million writes and lists, 10 million reads | No egress fees. |

Render's free web service was the other candidate. It has 0.1 CPU, 5 GB of bandwidth and a one-minute wake-up after 15 idle minutes, which is too slow for grading photos on a phone.

## Google Cloud Run with Cloudflare R2

The repository ships a `Dockerfile` (Python 3.12, gunicorn, `requirements-container.txt`) that runs on Cloud Run or any other container host.

### 1. Create the bucket (Cloudflare dashboard)

1. **R2 → Create bucket**, name `beantrace`, location automatic. Leave public access off.
2. **R2 → Manage API tokens → Create API token** with **Object Read & Write** on that bucket only. Note the access key ID, the secret access key and the S3 endpoint `https://<account id>.r2.cloudflarestorage.com`.
3. Optional: **R2 → Settings → Billing alert** or a spending limit, so a mistake cannot exceed the free tier.

### 2. Create the Google Cloud project (once)

```bash
gcloud projects create beantrace-pilot --set-as-default
gcloud billing projects link beantrace-pilot --billing-account <BILLING_ACCOUNT_ID>
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
```

Add a budget alert (Billing → Budgets & alerts, for example 1 USD) so any usage above the free tier is visible straight away.

Store the four secrets in Secret Manager (six active versions are free). Paste each value at the prompt so it does not enter the shell history:

```bash
for name in beantrace-password beantrace-session-key r2-access-key-id r2-secret-access-key; do
  read -rsp "$name: " value && echo && printf %s "$value" | gcloud secrets create "$name" --data-file=-
done
PROJECT_NUMBER=$(gcloud projects describe beantrace-pilot --format='value(projectNumber)')
gcloud projects add-iam-policy-binding beantrace-pilot \
  --member="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" --role=roles/secretmanager.secretAccessor
```

Generate the session key with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. To keep current sign-ins valid during the move, reuse the operator password and session key from the Vercel project instead.

### 3. Deploy

From the repository root:

```bash
gcloud run deploy beantrace --source . --region us-central1 --allow-unauthenticated \
  --cpu 1 --memory 1Gi --concurrency 8 --max-instances 2 --timeout 120 \
  --set-env-vars BEANTRACE_S3_BUCKET=beantrace,BEANTRACE_S3_ENDPOINT=https://<account id>.r2.cloudflarestorage.com \
  --set-secrets BEANTRACE_PASSWORD=beantrace-password:latest,BEANTRACE_SESSION_KEY=beantrace-session-key:latest,AWS_ACCESS_KEY_ID=r2-access-key-id:latest,AWS_SECRET_ACCESS_KEY=r2-secret-access-key:latest
```

`--source .` builds the image with Cloud Build (uploads follow `.gcloudignore`) and stores it in Artifact Registry. `us-central1` keeps the service in the free-tier region. `--max-instances 2` caps the cost of a traffic spike. Redeploy with the same command after code changes; secrets and variables carry over, so later runs need only `gcloud run deploy beantrace --source . --region us-central1`. The command prints the stable service URL (`https://beantrace-<hash>.us-central1.run.app`). Sign in at `/login` and open a lot to check the app.

`BEANTRACE_S3_BUCKET` switches the app to R2. Without it the app uses Vercel Blob as before. On R2 the app trusts one proxy hop (Cloud Run's front end) for the visitor address used by the sign-in limits and for the `https` scheme in QR links. Set `BEANTRACE_PROXY_HOPS` if another proxy or load balancer sits in front. `BEANTRACE_MANUAL_ONLY=1` works as described below.

For a custom domain (for example `intake.<roastery domain>`), map it under **Cloud Run → Manage custom domains**, or through Firebase Hosting in regions where domain mapping is unavailable. Print QR labels only once the final hostname is settled.

### 4. Move the existing records

`scripts/migrate_blob_to_r2.py` copies every Blob object to the bucket under the same key, skipping keys already copied, so it can be rerun. It needs the Blob store's read-write token (Vercel → Storage → the store → **.env.local**) and the R2 keys:

```bash
pip install -r requirements.txt boto3
export BLOB_READ_WRITE_TOKEN=... BEANTRACE_S3_BUCKET=beantrace BEANTRACE_S3_ENDPOINT=https://<account id>.r2.cloudflarestorage.com
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...
python scripts/migrate_blob_to_r2.py --dry-run
python scripts/migrate_blob_to_r2.py
```

While Vercel blocks the store for exceeding the Hobby limits, the copy cannot read it. Either wait for the 30-day block to end, or upgrade the Vercel team to Pro for the month of the move and downgrade afterwards. The copy uses one list per 1,000 objects and one read per object. Completed reviews also exist in the Drive `inspections` folder, but accounts, lots, drafts and delivery details exist only in Blob.

Stop intake on Vercel during the copy (or run the copy twice, the second time after the switch) so records saved in between are not left behind.

### 5. Switch over

1. Point the Drive Apps Script's `INTAKE_URL` script property and the Colab notebook at the Cloud Run URL.
2. Keep printed QR labels working: `python scripts/deploy_vercel.py --prod --redirect-to https://beantrace-<hash>.us-central1.run.app` replaces the Vercel app with a redirect of every path to the same path on Cloud Run. The redirect runs no function and reads no Blob storage. Then remove the Blob store from the Vercel project.
3. Print new labels from the Cloud Run hostname.

## Vercel (original deployment)

The Vercel setup below still works on a paid plan. Deploy the repository as a Flask project on Python 3.12 with a connected private Blob store that uses OIDC. Connecting the store adds `BLOB_STORE_ID`, and the app signs in to Blob with Vercel's short-lived OIDC token, so no read-write token is needed. The runtime logs show `Blob credential kind: oidc`. Set `BEANTRACE_PASSWORD` and a random `BEANTRACE_SESSION_KEY` as sensitive environment variables. Use the project’s stable production alias when printing QR labels. The hosted app detects crops, checks the photo and runs the bundled bean model (`models/bean.onnx`) through OpenCV. A model checkpoint trained in Colab can be evaluated with the local intake CLI. Promoting one to production is a separate decision.

### Grading mode and release checks

Set BEANTRACE_MANUAL_ONLY=1 in the target Vercel environment and redeploy to skip loading the bundled checkpoint for new inspections. The photo checks, cropper, human quality decisions and previous records remain available. Leave the variable unset for the existing model-assisted pilot. Locally, the corresponding intake option is --no-grade-model. The project lists USK-Coffee training data as non-commercial. Confirm model permissions or replace the checkpoint before a commercial rollout.

If VERCEL_ENV is preview and either sign-in setting is absent, the deployment serves only an overview and sample pages. It does not initialise Blob, load a model, accept passwords or register private routes. Production still requires both sign-in settings.

Check /login, /demo and a sample report on a preview. Use an isolated store for write tests. The read-only demo uses fixed examples even when the viewer has a signed-in session. Print production QR labels only on the stable production hostname.

The private store keeps delivery revisions under the details/ prefix. Include this prefix in storage backups. The Drive inspection feed still contains only inspection evidence.

### Deploy without the Vercel CLI

`python scripts/deploy_vercel.py --prod` uploads this folder to the project that serves `beantrace-eight.vercel.app` and waits for the build. It reads a Vercel token from `VERCEL_TOKEN` or `~/.config/beantrace/vercel-token` and follows `.vercelignore`. Run it with `--dry-run` to list the files first. `pyproject.toml` stays out of the upload, so Vercel installs the hosted app's packages from `requirements.txt`. The project's optional training and Colab extras do not resolve on Vercel's builder.

## Google Drive and training

Open the supplied BeanTrace notebook in Colab, mount the Drive account that owns the BeanTrace folder, and run the setup and sync cells. The operator password prompt is hidden. Completed reviews become one ZIP per tray under `BeanTrace/inspections`. The ZIP includes the original photo, overview, reviewed labels and crops. Syncing again picks up new completed reviews. Drafts stay in intake. The source wheel placed next to the notebook allows a private-repository project to train without a GitHub credential in Colab.

After collecting reviewed examples across at least three independent lots, run the dataset and training cells. Inspect the class counts in every split. The notebook saves the checkpoint and metrics under a new `BeanTrace/models` run directory. It excludes the reserved synthetic example lot `Demo · synthetic tray`. A notebook session uses a Colab runtime only while the owner runs it.

## Enable background copies to Drive

For copies between Colab sessions, use the supplied [Google Apps Script](../scripts/drive_mirror.gs). The trigger runs in the Drive owner's Google account.

1. Open your project in [Apps Script](https://script.google.com/home), or create one for a new installation. In **Editor → Files → Code.gs**, replace the placeholder with the full supplied script and click **Save project**. The function menu lists `installMirror` and `mirrorReviews` after the editor saves the code. If the menu stays empty, check that you pasted into a script (`.gs`) file and resolve any syntax error shown on save.
2. In **Project settings → Script properties**, set `INTAKE_URL` to the stable HTTPS app origin, `BEANTRACE_PASSWORD` to the roastery operator password, and `INSPECTIONS_FOLDER_ID` to the ID of the existing **inspections** folder inside BeanTrace.
3. Select **installMirror** in the editor, run it once and approve the Google permissions. It copies outstanding reviews, then installs one ten-minute trigger. Check **Executions** for success. Rerunning installation reuses the trigger. Remove the trigger under **Triggers** to stop background copies.

The scheduled and Colab paths use the same archive names. Trigger installation and permission approval are separate from access to the hosting project.

## Public-dataset training in Colab

[BeanTrace-public-datasets.ipynb](../notebooks/BeanTrace-public-datasets.ipynb) trains a roast-level model (Kaggle) or a green-bean grade model (USK-Coffee) on a Colab GPU. Put `beantrace-0.2.0-py3-none-any.whl` or newer in the BeanTrace Drive folder. Rebuild it with `pip wheel . --no-deps -w dist` after code changes.

- **Roast (Kaggle):** add the Colab secrets `KAGGLE_USERNAME` and `KAGGLE_KEY` from a Kaggle API token. The first run downloads the dataset and stores `BeanTrace/datasets/coffee-roast-224.zip`, which later runs reuse.
- **Grade (USK-Coffee):** download the dataset from the official site and upload it as `BeanTrace/datasets/usk-coffee.zip`.

Each run writes `best.pt`, `config.json`, `dataset.json` (source, licence, split counts and a duplicate-image check), `history.json`, the val and test metrics and `results.png` to `BeanTrace/models/<dataset>-<UTC time>/`.

To use a grade run during intake, copy its `best.pt` from Drive and start the local app with `beantrace-intake --grade-checkpoint path/to/best.pt`. The hosted app cannot load `.pt` checkpoints: it installs no PyTorch, so the image stays small on Cloud Run and fits a Vercel function. It runs the bundled ONNX bean model instead.
