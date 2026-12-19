# AWS Deployment Guide (Manual Execution Only)

> **Important:** Nothing in this repository deploys resources, executes Athena SQL, uploads files to AWS, or calls paid AWS APIs automatically. Every AWS step below is for **manual review and execution by you** only after confirming billing/credits and Rekognition availability in your AWS account.

---

## 1. Dual-Mode Architecture Overview

This project combines **two independent processing modes** inside one Streamlit dashboard (`app.py`) with **live mode switching and zero restarts**:

```text
                         ┌─────────────────────────────────────┐
                         │  Unified Streamlit Cyber-SOC UI     │
                         │  (Top Bar: Local AI | AWS Cloud)    │
                         └──────────────┬──────────────┬───────┘
                                        │              │
                 LOCAL AI MODE (default)│              │AWS CLOUD MODE (optional)
                                        ▼              ▼
                     ┌──────────────────────┐   ┌───────────────────────────────┐
                     │ Pillow/OpenCV Prep   │   │ Pillow/OpenCV + Rekognition   │
                     │ Falconsai ViT (CPU)  │   │ Prep (WebP→PNG, ≥80px, ≤15MB) │
                     │ Decision Engine      │   │ Upload → S3 (uploads/)        │
                     │ SQLite Local DB      │   └───────────────┬───────────────┘
                     │ (zero AWS calls)     │                   ▼
                     └──────────────────────┘   ┌───────────────────────────────┐
                                                │ S3 ObjectCreated (uploads/)   │
                                                │ → AWS Lambda (Python 3.12)    │
                                                │ → Amazon Rekognition          │
                                                │   (DetectModerationLabels)    │
                                                │ → Dual-compatible JSON saved  │
                                                │   to S3 (results/)            │
                                                └───────────────┬───────────────┘
                                                                ▼
                                                ┌───────────────────────────────┐
                                                │ Amazon Athena (Glue Catalog)  │
                                                │ image_moderation_db.          │
                                                │ moderation_results            │
                                                └───────────────────────────────┘
```

### Key Safety & Compatibility Guarantees
- **Local AI Mode stays independent:** `Falconsai/nsfw_image_detection` and `data/moderation_history.db` work completely offline even without AWS credentials or `boto3`.
- **No mixed confidence scores:** Local Softmax probabilities (`normal` + `nsfw` = `100%`) are never mixed with Rekognition's independent `0–100%` label confidence scores, and zero detected Rekognition labels never produce a fabricated safety percentage.
- **No recursive Lambda triggers:** S3 triggers fire **only** on `uploads/`. Lambda writes JSON outputs to `results/`.
- **Backward-compatible Athena schema:** Existing `image_moderation_db.moderation_results` records are preserved using non-destructive `ALTER TABLE ... ADD COLUMNS` and `COALESCE`/`TRY` queries.

---

## 2. Target Development Configuration

| Setting | Value |
| :--- | :--- |
| AWS Region | `ap-south-1` (Mumbai) |
| S3 Bucket | `image-moderation-pipeline-2026-unique` |
| S3 Upload Prefix | `uploads/` |
| S3 Results Prefix | `results/` |
| Athena Query Results Prefix | `athena-results/` |
| Athena Database | `image_moderation_db` |
| Athena Table | `moderation_results` |
| Athena Workgroup | `primary` (or a dedicated workgroup with a 100 MB scan cutoff) |
| Lambda Handler | `aws_lambda.handler.lambda_handler` |
| Lambda Package Path (local) | `dist/lambda_moderation.zip` |

---

## 3. Pre-Deployment Checks (Step 0 — Do This First)

1. **Confirm AWS Free Plan / Billing / Credits:**
   - Open **AWS Console → Billing and Cost Management**.
   - Check your **Credits** balance and confirm whether **Amazon Rekognition** is available in `ap-south-1` on your current account plan.
   - Set up a **Billing Budget / Free-Tier Alert** (e.g., `$1` and `$5` email alerts) before sending any live requests.
2. **Never use your AWS Root User for the app:**
   - Create or use a dedicated IAM user/role with least-privilege permissions and authenticate locally via `aws configure --profile <your-profile>`.
   - **Never** hardcode AWS access keys or secret keys in `.py`, `.env.example`, or Git commits.
3. **Check local readiness (100% offline):**
   - Local model cache present: `local_models/Falconsai--nsfw_image_detection` (verified present)
   - Local SQLite history DB present: `data/moderation_history.db` (verified present)
   - Run tests before deploying anything:
     ```powershell
     .\.venv\Scripts\pytest.exe -v
     ```

---

## 4. Step-by-Step Manual AWS Deployment Checklist

### Step 1: Verify Private Amazon S3 Bucket
Reference template: [s3_bucket_config.json](file:///c:/Users/Dell/OneDrive/Desktop/AWS%20Project/aws/s3_bucket_config.json)

1. Open **Amazon S3** in region **`ap-south-1` (Mumbai)**.
2. Select your bucket **`image-moderation-pipeline-2026-unique`**.
3. Confirm **Block all public access** is **ON** (all 4 settings enabled).
4. Confirm **Default encryption** uses **SSE-S3 (`AES256`)**.
5. Confirm prefixes exist (or will be created automatically on write):
   - `uploads/` — uploaded images (`.jpg`, `.jpeg`, `.png`; WebP is converted to `.png` locally before upload)
   - `results/` — single-line JSON moderation results written by Lambda
   - `athena-results/` — temporary Athena query outputs
6. *(Optional cost control)* Add an **S3 Lifecycle Rule** expiring objects under `athena-results/` after **14 days**. Do **not** expire `uploads/` or `results/` if you want to keep test history.

### Step 2: Configure IAM Roles & Least-Privilege Policies
Reference templates:
- [iam_lambda_trust_policy.json](file:///c:/Users/Dell/OneDrive/Desktop/AWS%20Project/aws/iam_lambda_trust_policy.json)
- [iam_lambda_permissions_policy.json](file:///c:/Users/Dell/OneDrive/Desktop/AWS%20Project/aws/iam_lambda_permissions_policy.json)
- [iam_streamlit_app_policy.json](file:///c:/Users/Dell/OneDrive/Desktop/AWS%20Project/aws/iam_streamlit_app_policy.json)

1. **Lambda Execution Role** (replace placeholders `<YOUR_AWS_ACCOUNT_ID>`, `<YOUR_REGION>`, `<YOUR_UNIQUE_S3_BUCKET>`, `<YOUR_LAMBDA_FUNCTION_NAME>` inside AWS Console only — do **not** commit your account ID to Git):
   - Trust policy: `iam_lambda_trust_policy.json` (allows `lambda.amazonaws.com` to assume the role).
   - Permissions policy: `iam_lambda_permissions_policy.json`:
     - `s3:GetObject` on `uploads/*`
     - `s3:GetObject` + `s3:PutObject` on `results/*`
     - `s3:ListBucket` restricted via `s3:prefix` to `uploads/*` and `results/*`
     - `rekognition:DetectModerationLabels` on `*` *(AWS requires `*` because Rekognition image moderation does not support resource-level ARNs)*
     - CloudWatch Logs (`logs:CreateLogGroup`, `logs:CreateLogStream`, `logs:PutLogEvents`) scoped to `/aws/lambda/<YOUR_LAMBDA_FUNCTION_NAME>`
2. **Streamlit Local Client Policy** (`iam_streamlit_app_policy.json`):
   - Attach to your IAM user/role profile (`AWS_PROFILE`).
   - Replace `<YOUR_ATHENA_RESULTS_PREFIX>` with `athena-results/`, `<YOUR_ATHENA_WORKGROUP>` with your active workgroup (e.g., `primary` or a custom workgroup), `<YOUR_ATHENA_DATABASE>` with `image_moderation_db`, and `<YOUR_ATHENA_TABLE>` with `moderation_results`.
   - *Safety option:* Remove the `DeleteScopedTestModerationObjectsOnly` statement if you want to prevent the dashboard's **Clear S3 Records** button from deleting objects in S3.

### Step 3: Build Lambda Package Offline & Upload Manually
Packager script: [package_lambda.py](file:///c:/Users/Dell/OneDrive/Desktop/AWS%20Project/scripts/package_lambda.py)

1. Build the zip archive locally (pure Python standard library — **no** PyTorch, Transformers, or SQLite inside):
   ```powershell
   .\.venv\Scripts\python.exe scripts\package_lambda.py
   ```
   This creates `dist/lambda_moderation.zip` containing `aws_lambda/*.py` at the archive root.
2. In **AWS Console → Lambda (`ap-south-1`)**:
   - Select your existing Lambda function (or create a Python **3.12** function with the execution role from Step 2).
   - Upload `dist/lambda_moderation.zip`.
   - Set **Handler** to: `aws_lambda.handler.lambda_handler`
   - Set **Timeout** to `30` seconds and **Memory** to `256 MB` (sufficient since the handler uses only Python stdlib + runtime `boto3`).
   - Set **Environment Variables** on the Lambda function:
     - `AWS_S3_UPLOADS_PREFIX=uploads/`
     - `AWS_S3_RESULTS_PREFIX=results/`
     - `DEFAULT_SAFE_THRESHOLD=0.70`
     - `DEFAULT_FLAG_THRESHOLD=0.60`
     - `DEFAULT_REVIEW_FLOOR=0.25`
     - `AWS_REKOGNITION_MIN_CONFIDENCE=25.0`
3. Verify the resource-based S3 invoke permission matches [lambda_s3_invoke_permission.json](file:///c:/Users/Dell/OneDrive/Desktop/AWS%20Project/aws/lambda_s3_invoke_permission.json) (`Principal: s3.amazonaws.com`, `SourceArn: arn:aws:s3:::image-moderation-pipeline-2026-unique`).

### Step 4: Verify S3 Event Notification (Strictly Scoped!)
1. In **Amazon S3 → `image-moderation-pipeline-2026-unique` → Properties → Event notifications**:
   - **Event types:** `All object create events` (`s3:ObjectCreated:*`)
   - **Prefix:** `uploads/` (**mandatory** — prevents recursive Lambda triggers!)
   - **Destination:** Your Lambda function from Step 3.
2. Double-check there is **no** trigger covering `results/` or the bucket root.

### Step 5: Run Non-Destructive Athena Schema Migration
Reference SQL: [athena_setup.sql](file:///c:/Users/Dell/OneDrive/Desktop/AWS%20Project/aws/athena_setup.sql)

1. Open **Amazon Athena Query Editor** in `ap-south-1`.
2. Ensure query result location is set to `s3://image-moderation-pipeline-2026-unique/athena-results/`.
3. **Do NOT drop `moderation_results` or delete your existing 2 records.**
4. Copy **Option A** (uncommented) from [athena_setup.sql](file:///c:/Users/Dell/OneDrive/Desktop/AWS%20Project/aws/athena_setup.sql) and run:
   ```sql
   ALTER TABLE image_moderation_db.moderation_results ADD COLUMNS (
       id STRING,
       filename STRING,
       s3_key STRING,
       etag STRING,
       predicted_label STRING,
       confidence DOUBLE,
       all_scores MAP<STRING, DOUBLE>,
       rekognition_labels ARRAY<STRUCT<name:STRING, parent_name:STRING, confidence:DOUBLE, raw_confidence:DOUBLE>>,
       decision STRING,
       processing_mode STRING,
       processing_time_ms DOUBLE,
       explanation STRING,
       limitations_note STRING,
       model_id STRING,
       width INT,
       height INT,
       mode STRING,
       original_filename STRING,
       timestamp STRING
   );
   ```
5. Verify existing records remain intact with a read-only check:
   ```sql
   SELECT image, status, processed_at, decision, processing_mode
   FROM image_moderation_db.moderation_results
   LIMIT 10;
   ```
   Existing rows will show their original values and `NULL` for new columns; the app normalizes them cleanly using `COALESCE` and `TRY`.

*(Option B in `athena_setup.sql` is only for creating a brand-new table from scratch.)*

### Step 6: Configure Local `.env` (Keep Secrets Out of Git)
Template: [.env.example](file:///c:/Users/Dell/OneDrive/Desktop/AWS%20Project/.env.example) (`.env` is already ignored by [.gitignore](file:///c:/Users/Dell/OneDrive/Desktop/AWS%20Project/.gitignore)).

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Edit `.env` to match your AWS CLI profile name (do **not** paste access keys into `.env`):
   - Keep `MODERATION_BACKEND=local` so the app always starts offline in Local AI Mode (you can switch live to AWS Cloud Mode inside the UI).
   - Uncomment `# AWS_PROFILE=<your-aws-cli-profile>` and set your local AWS CLI profile name.
   - Align `AWS_ATHENA_WORKGROUP` with whichever workgroup exists in your account (`primary` or a custom workgroup created from [athena_workgroup_config.json](file:///c:/Users/Dell/OneDrive/Desktop/AWS%20Project/aws/athena_workgroup_config.json)).
   - Optionally set `AWS_REKOGNITION_MIN_CONFIDENCE=25.0` if you want `.env` to match Lambda's default directly (see Section 5 below).

### Step 7: Safe End-to-End Manual Verification Plan
1. Start the app locally:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```
2. Verify **Local AI Mode** first (zero AWS calls): upload one harmless PNG, check `Moderation History` and `Analytics`.
3. Switch the top bar to **AWS Cloud Mode** (no restart required):
   - Open **Moderation History** and confirm your existing 2 Athena records load without errors.
   - Upload **1 harmless PNG** (≥ 80×80 px, ≤ 15 MB) and verify:
     - S3 `uploads/` receives the image.
     - CloudWatch Logs shows 1 successful Lambda invocation.
     - S3 `results/` receives a single-line dual-compatible `.json` file.
     - Dashboard shows verdict, `"No labels detected"` if clean (no fabricated safety percentage), processing time, and timestamp.
   - Upload **1 harmless WebP** and verify it converts to `.png` with `original-filename` metadata and completes cleanly.
   - Click **`🔄 Refresh AWS Data`** on **Moderation History** and confirm the new rows appear alongside the 2 legacy records.

### Step 8: Cost Safety & Cleanup Checklist
- Check **Billing Dashboard → Bills / Credits** after testing 2–3 images.
- Keep `BytesScannedCutoffPerQuery` enabled (`104857600` = 100 MB) if using a custom Athena workgroup from [athena_workgroup_config.json](file:///c:/Users/Dell/OneDrive/Desktop/AWS%20Project/aws/athena_workgroup_config.json).
- If you created temporary test objects and no longer need them, remove **only** the specific test keys you uploaded (or use the scoped **Clear S3 Records** expander after reading its caution warning). Never delete the bucket or `data/moderation_history.db` unless intended.
- When finished demonstrating the project, switch `.env` / UI back to **Local AI Mode** so no accidental AWS calls are made.

---

## 5. Configuration Notes Found During Final Validation

| Item | Finding | Action Required (Manual) |
| :--- | :--- | :--- |
| **`.env` file** | Not present locally yet (expected — keeps repo clean). | Copy `.env.example` → `.env` and set `AWS_PROFILE` before trying live AWS Cloud Mode. |
| **`dist/lambda_moderation.zip`** | Not built yet. | Run `.\.venv\Scripts\python.exe scripts\package_lambda.py` before uploading Lambda code. |
| **`AWS_REKOGNITION_MIN_CONFIDENCE`** | `.env.example` lists `50.0`, while `aws_lambda/handler.py` defaults to `25.0`. Note that `RekognitionThresholds.effective_min_confidence` automatically clamps this down to `min(min_rekognition_confidence, max(10.0, (1.0 - safe_threshold) * 100))` — so at `safe_threshold=0.70`, `50.0` becomes `30.0`, whereas `25.0` stays `25.0`. | Optionally change `.env` to `25.0` for consistent `REVIEW` sensitivity between 25%–59%. |
| **Athena Workgroup** | `.env.example` uses `primary`, while `athena_workgroup_config.json` templates a custom workgroup with a 100 MB scan limit. | Match `AWS_ATHENA_WORKGROUP` and `iam_streamlit_app_policy.json` to the exact workgroup you use. |
| **Optional `s3:DeleteObject`** | `iam_streamlit_app_policy.json` grants `s3:DeleteObject` scoped to `uploads/*` and `results/*` for the dashboard's **Clear S3 Records** button. | Omit that statement in IAM if you want strictly upload/read access. |
| **Pre-existing dirty files** | `docs/screenshots/01–04*.png` and `AWS Project.lnk` were already modified/untracked earlier and were left untouched. | Review/commit or revert separately as desired. |
