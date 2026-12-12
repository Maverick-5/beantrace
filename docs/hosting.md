# Hosted intake, Drive and Colab

The Flask entry point is `app.py`. The hosted app stores original photo chunks, crop evidence and completed reviews in private Vercel Blob storage. Lot and inspection IDs are stable. It accepts JPEG, PNG and WebP up to 16 MiB in 1 MiB requests. Staff request accounts at `/signup`. The operator account (`roaster`) is the built-in admin that approves them and sets each role at `/admin/users` (see the README for viewer, inspector and admin rights). Accounts and decisions are stored as private, append-only Blob records under `users/`. Keep the operator password within the roastery. The local SQLite CLI remains available for offline collection. Existing local SQLite records require a separate migration if they are needed online.

## Vercel

Deploy the repository as a Flask project on Python 3.12 with a connected private Blob store that uses OIDC. Connecting the store adds `BLOB_STORE_ID`, and the app signs in to Blob with Vercel's short-lived OIDC token, so no read-write token is needed. The runtime logs show `Blob credential kind: oidc`. Set `BEANTRACE_PASSWORD` and a random `BEANTRACE_SESSION_KEY` as sensitive environment variables. Use the project’s stable production alias when printing QR labels. The hosted app detects crops, checks the photo and runs the bundled bean model (`models/bean.onnx`) through OpenCV. A model checkpoint trained in Colab can be evaluated with the local intake CLI. Promoting one to production is a separate decision.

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

The scheduled and Colab paths use the same archive names. Trigger installation and permission approval are separate from authorization of the Vercel team.

## Public-dataset training in Colab

[BeanTrace-public-datasets.ipynb](../notebooks/BeanTrace-public-datasets.ipynb) trains a roast-level model (Kaggle) or a green-bean grade model (USK-Coffee) on a Colab GPU. Put `beantrace-0.2.0-py3-none-any.whl` or newer in the BeanTrace Drive folder. Rebuild it with `pip wheel . --no-deps -w dist` after code changes.

- **Roast (Kaggle):** add the Colab secrets `KAGGLE_USERNAME` and `KAGGLE_KEY` from a Kaggle API token. The first run downloads the dataset and stores `BeanTrace/datasets/coffee-roast-224.zip`, which later runs reuse.
- **Grade (USK-Coffee):** download the dataset from the official site and upload it as `BeanTrace/datasets/usk-coffee.zip`.

Each run writes `best.pt`, `config.json`, `dataset.json` (source, licence, split counts and a duplicate-image check), `history.json`, the val and test metrics and `results.png` to `BeanTrace/models/<dataset>-<UTC time>/`.

To use a grade run during intake, copy its `best.pt` from Drive and start the local app with `beantrace-intake --grade-checkpoint path/to/best.pt`. The hosted Vercel app cannot load `.pt` checkpoints because PyTorch does not fit a Vercel function. It runs the bundled ONNX bean model instead.
