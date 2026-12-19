-- Undeployed Amazon Athena & AWS Glue Data Catalog DDL (Review Only — Do NOT Run Automatically)
-- Target Development Config:
--   Region:   ap-south-1 (Mumbai)
--   Bucket:   image-moderation-pipeline-2026-unique
--   Database: image_moderation_db
--   Table:    moderation_results
--   Location: s3://image-moderation-pipeline-2026-unique/results/
--   Output:   s3://image-moderation-pipeline-2026-unique/athena-results/ (configurable via AWS_ATHENA_OUTPUT_LOCATION)
--
-- IMPORTANT: Existing table `image_moderation_db.moderation_results` already contains two test records
-- with columns: (image, bucket, status, moderation_labels, moderation_model_version, processed_at).
-- NEVER drop the table or delete S3 results. Use Option A below for the existing table!

-- =============================================================================
-- OPTION A (RECOMMENDED FOR EXISTING TABLE): Non-destructive column migration
-- =============================================================================
-- Run ONLY after reviewing in Amazon Athena Query Editor with your approval:
--
-- ALTER TABLE image_moderation_db.moderation_results ADD COLUMNS (
--     id STRING,
--     filename STRING,
--     s3_key STRING,
--     etag STRING,
--     predicted_label STRING,
--     confidence DOUBLE,
--     all_scores MAP<STRING, DOUBLE>,
--     rekognition_labels ARRAY<STRUCT<name:STRING, parent_name:STRING, confidence:DOUBLE, raw_confidence:DOUBLE>>,
--     decision STRING,
--     processing_mode STRING,
--     processing_time_ms DOUBLE,
--     explanation STRING,
--     limitations_note STRING,
--     model_id STRING,
--     width INT,
--     height INT,
--     mode STRING,
--     original_filename STRING,
--     timestamp STRING
-- );
--
-- Existing rows retain their original 6 columns untouched; new columns read as NULL
-- for those older rows and are normalized via COALESCE/TRY in database/athena_store.py.

-- =============================================================================
-- OPTION B (FRESH SETUP ONLY): Create unified dual-compatible external table
-- =============================================================================
CREATE DATABASE IF NOT EXISTS <YOUR_ATHENA_DATABASE>;

CREATE EXTERNAL TABLE IF NOT EXISTS <YOUR_ATHENA_DATABASE>.<YOUR_ATHENA_TABLE> (
    image STRING,
    bucket STRING,
    status STRING,
    moderation_labels ARRAY<STRUCT<Name:STRING, ParentName:STRING, Confidence:DOUBLE>>,
    moderation_model_version STRING,
    processed_at STRING,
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
)
ROW FORMAT SERDE 'org.openx.data.jsonserde.JsonSerDe'
WITH SERDEPROPERTIES (
    'ignore.malformed.json' = 'true'
)
STORED AS TEXTFILE
LOCATION 's3://<YOUR_UNIQUE_S3_BUCKET>/results/'
TBLPROPERTIES ('classification' = 'json');
