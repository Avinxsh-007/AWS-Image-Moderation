# Drafted AWS Infrastructure Templates (Undeployed)

All files in `aws/` are **local, undeployed configuration templates** prepared for Milestone 11. No AWS resources have been created, and no AWS API calls are executed by this repository in local mode.

## Files Included

| File | Purpose |
| :--- | :--- |
| `s3_bucket_config.json` | Private S3 bucket settings (`BlockPublicAcls`, `SSE-S3 AES256`), lifecycle cleanup for Athena outputs, and S3 `ObjectCreated` notification scoped strictly to `uploads/`. |
| `iam_lambda_trust_policy.json` | Least-privilege trust policy allowing `lambda.amazonaws.com` in your account to assume the Lambda execution role. |
| `iam_lambda_permissions_policy.json` | Scoped Lambda permissions: read `uploads/*`, write JSON to `results/*`, call `rekognition:DetectModerationLabels`, and write CloudWatch logs. |
| `iam_streamlit_app_policy.json` | Scoped dashboard permissions: upload to `uploads/*`, read results/images, run Athena queries in your workgroup, and read Glue table metadata. |
| `athena_workgroup_config.json` | Athena workgroup template with configurable S3 output location, `SSE_S3` encryption, and a 100 MB per-query scan safety cutoff. |
| `athena_setup.sql` | Non-destructive `ALTER TABLE ADD COLUMNS` migration guide (preserving existing `moderation_results` records) plus `CREATE EXTERNAL TABLE` DDL for fresh setups over `s3://<YOUR_UNIQUE_S3_BUCKET>/results/`. |

## Key Safety Design Choices

1. **No Recursive Lambda Triggers:** S3 triggers fire **only** on `prefix: "uploads/"`. Lambda writes JSON records to `results/`, so writing results never re-triggers Lambda.
2. **Private & Encrypted S3:** All four S3 Block Public Access flags are `true`, and `SSE-S3 (AES256)` encryption is enabled by default.
3. **Configurable Athena Output Location:** Set `AWS_ATHENA_RESULTS_PREFIX` (default `athena-results/`) or `AWS_ATHENA_OUTPUT_LOCATION` (`s3://...`) in `.env` without editing code.
4. **No Hardcoded Secrets:** Replace `<YOUR_AWS_ACCOUNT_ID>`, `<YOUR_UNIQUE_S3_BUCKET>`, `<YOUR_REGION>`, `<YOUR_LAMBDA_FUNCTION_NAME>`, `<YOUR_ATHENA_WORKGROUP>`, `<YOUR_ATHENA_DATABASE>`, `<YOUR_ATHENA_TABLE>`, and `<YOUR_ATHENA_RESULTS_PREFIX>` only inside your AWS account when you approve deployment later.
