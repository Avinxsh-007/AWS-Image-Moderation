-- Undeployed Amazon Athena & AWS Glue Data Catalog DDL (Review Only)
-- Replace placeholders (<YOUR_ATHENA_DATABASE>, <YOUR_ATHENA_TABLE>, <YOUR_UNIQUE_S3_BUCKET>)
-- before executing inside the Amazon Athena Query Editor in a later deployment milestone.
-- If AWS_S3_RESULTS_PREFIX is customized away from 'results/', update LOCATION below to match.
-- Configure your Athena query-results S3 output path in Workgroup Settings or via AWS_ATHENA_OUTPUT_LOCATION.

CREATE DATABASE IF NOT EXISTS <YOUR_ATHENA_DATABASE>;

CREATE EXTERNAL TABLE IF NOT EXISTS <YOUR_ATHENA_DATABASE>.<YOUR_ATHENA_TABLE> (
    id STRING,
    filename STRING,
    s3_key STRING,
    predicted_label STRING,
    confidence DOUBLE,
    all_scores MAP<STRING, DOUBLE>,
    decision STRING,
    processing_time_ms DOUBLE,
    explanation STRING,
    limitations_note STRING,
    model_id STRING,
    width INT,
    height INT,
    mode STRING,
    timestamp STRING
)
ROW FORMAT SERDE 'org.openx.data.jsonserde.JsonSerDe'
WITH SERDEPROPERTIES (
    'ignore.malformed.json' = 'true'
)
STORED AS TEXTFILE
LOCATION 's3://<YOUR_UNIQUE_S3_BUCKET>/results/'
TBLPROPERTIES ('classification' = 'json');
