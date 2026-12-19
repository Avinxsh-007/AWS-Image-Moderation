# Cloud-Based Automated Image Moderation Pipeline Using AWS Rekognition

<p align="center">
  **An AI-powered, dual-mode image moderation platform built with Python, Streamlit, and Amazon Web Services.**
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" />
  <img src="https://img.shields.io/badge/AWS-Cloud%20Integration-orange?logo=amazonaws" />
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit" />
  <img src="https://img.shields.io/badge/Testing-Pytest-green?logo=pytest" />
</p>

---

## 1. Project Overview

The **Cloud-Based Automated Image Moderation Pipeline Using AWS Rekognition** is an image moderation platform designed to analyze uploaded images, identify potentially inappropriate content, and generate moderation decisions through an interactive dashboard.

The application supports two execution modes:

- **Local Mode:** Performs image analysis using a locally hosted Vision Transformer model and stores moderation history in SQLite.
- **AWS Cloud Mode:** Uses Amazon S3, AWS Lambda, Amazon Rekognition, and Amazon Athena to perform cloud-based image moderation and analytics.

The system applies a configurable moderation policy to classify results into three categories:

| Decision | Description |
|---|---|
| SAFE | No moderation conditions were triggered by the configured policy. |
| FLAGGED | The result meets the configured criteria for flagging. |
| REVIEW | The result requires additional attention or manual review. |

The goal is to demonstrate how AI-based image analysis can be integrated with serverless cloud computing, object storage, and data analytics.

## 2. Key Features

- Dual execution modes: Local and AWS Cloud.
- Interactive Streamlit dashboard.
- Image upload and automated moderation.
- Configurable moderation decision thresholds.
- SAFE, FLAGGED, and REVIEW classifications.
- Local AI inference using a Vision Transformer model.
- AWS-based moderation using Amazon Rekognition.
- Image storage using Amazon S3.
- Serverless processing using AWS Lambda.
- Moderation result storage in Amazon S3.
- Queryable moderation history using Amazon Athena.
- Local SQLite-based history.
- Interactive charts and analytics.
- Automated tests using Pytest.

## 3. System Architecture

### 3.1 Local Architecture

Local Mode performs image analysis on the machine running the application.

```text
                  USER
                    |
                    v
            STREAMLIT DASHBOARD
                    |
                    v
           IMAGE UPLOAD & VALIDATION
                    |
                    v
           LOCAL MODERATION ENGINE
                    |
                    v
          VISION TRANSFORMER MODEL
                    |
                    v
           MODERATION DECISION
                    |
             +------+------+
             |      |      |
             v      v      v
            SAFE  FLAGGED REVIEW
                    |
                    v
             SQLITE DATABASE
                    |
                    v
           DASHBOARD ANALYTICS
```

### 3.2 AWS Cloud Architecture

AWS Cloud Mode uses AWS services for image processing, moderation, and result storage.

```text
                    USER
                      |
                      v
             STREAMLIT DASHBOARD
                      |
                      v
              IMAGE UPLOAD
                      |
                      v
                AMAZON S3
                 (uploads/)
                      |
                      v
                AWS LAMBDA
                      |
                      v
            AMAZON REKOGNITION
                      |
                      v
           MODERATION POLICY ENGINE
                      |
                      v
              MODERATION RESULT
                      |
                      v
                AMAZON S3
                 (results/)
                      |
                      v
              AWS GLUE CATALOG
                      |
                      v
               AMAZON ATHENA
                      |
                      v
             STREAMLIT DASHBOARD
                 (Analytics)
```

**AWS IAM** manages permissions and access between the application and AWS services.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Dashboard | Streamlit |
| Local AI Model | Vision Transformer (ViT) |
| Deep Learning | PyTorch |
| Model Framework | Hugging Face Transformers |
| Cloud Platform | Amazon Web Services |
| Object Storage | Amazon S3 |
| Serverless Processing | AWS Lambda |
| Image Moderation | Amazon Rekognition |
| Query Engine | Amazon Athena |
| Data Catalog | AWS Glue Data Catalog |
| Access Management | AWS IAM |
| Local Database | SQLite |
| Data Processing | Pandas |
| Visualization | Plotly |
| Testing | Pytest |
| AWS SDK | Boto3 |

## 5. AWS Services Used

### Amazon S3
Stores uploaded images and generated moderation result records.

Project storage prefixes:

- `uploads/` – Uploaded images.
- `results/` – Moderation result JSON records.
- `athena-results/` – Athena query output.

### AWS Lambda
Runs the serverless moderation processing workflow.

Responsibilities include:

- Processing S3 image-upload events.
- Calling Amazon Rekognition.
- Applying the moderation decision policy.
- Generating moderation result records.
- Storing results in Amazon S3.

### Amazon Rekognition
Analyzes images using its moderation-label detection capability.

The application uses moderation labels and confidence values as inputs to its configurable moderation decision policy.

### Amazon Athena
Queries moderation records stored in Amazon S3.

It supports moderation history and analytical queries through the configured Glue Data Catalog.

### AWS IAM
Controls permissions for accessing AWS services and resources.

IAM permissions should follow the principle of least privilege.

## 6. Moderation Decision Policy

The application uses a configurable decision policy to categorize moderation results.

| Decision | Purpose |
|---|---|
| SAFE | No configured moderation condition was triggered. |
| FLAGGED | A configured moderation condition was met. |
| REVIEW | Additional verification is recommended. |

The decision policy uses configurable thresholds rather than treating every model prediction as an absolute conclusion.

The AWS moderation policy is implemented in:

`aws_lambda/rekognition_policy.py`

**Important:** Amazon Rekognition moderation results are automated predictions. A SAFE decision does not guarantee that an image is harmless or appropriate in every context.

## 7. Project Folder Structure

```text
AWS-Image-Moderation/
│
├── .streamlit/
│
├── aws/
│   ├── README.md
│   └── athena_setup.sql
│
├── aws_lambda/
│   ├── handler.py
│   └── rekognition_policy.py
│
├── data/
│
├── database/
│   ├── sqlite_store.py
│   ├── athena_store.py
│   └── cached_store.py
│
├── docs/
│   └── architecture/
│
├── frontend/
│   ├── charts.py
│   ├── pages.py
│   └── styles.py
│
├── local_models/
│
├── models/
│   ├── classifier.py
│   └── model_loader.py
│
├── scripts/
│   └── package_lambda.py
│
├── services/
│   ├── backend_factory.py
│   ├── decision_engine.py
│   ├── interfaces.py
│   ├── moderation_service.py
│   └── aws_moderation_service.py
│
├── test_data/
│
├── tests/
│
├── utils/
│   ├── config.py
│   ├── exceptions.py
│   ├── image_utils.py
│   ├── memory_utils.py
│   └── aws_config.py
│
├── .env.example
├── .gitignore
├── app.py
├── requirements.txt
├── requirements-aws-dev.txt
└── README.md
```

*This is a high-level representation of the repository. Additional supporting files may exist within individual directories.*

## 8. Installation and Setup

### Prerequisites

- Python 3.10 or later, compatible with the project dependencies.
- Git.
- Windows, Linux, or macOS.
- AWS account for AWS Cloud Mode.
- Appropriate AWS IAM permissions.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Avinxsh-007/AWS-Image-Moderation.git

cd AWS-Image-Moderation
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

Install the optional AWS development dependencies if required by your testing setup:

```bash
pip install -r requirements-aws-dev.txt
```

### Step 5: Configure Environment Variables

Use `.env.example` as the reference for creating your local `.env` configuration file.

Configure the required values for your selected execution mode.

Never commit `.env` files, AWS access keys, secret keys, or other sensitive credentials to GitHub.

### Step 6: Launch the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 9. Execution Modes

### Local Mode

Local Mode runs the moderation workflow using the locally configured AI model and SQLite storage.

It is suitable for:

- Local development.
- Testing image moderation.
- Demonstrating the dashboard.
- Running without the AWS cloud pipeline.

### AWS Cloud Mode

AWS Cloud Mode connects the application to the configured AWS resources.

The general workflow is:

1. Select AWS Cloud Mode in the dashboard.
2. Upload an image through the application.
3. Store the uploaded image in the configured S3 bucket.
4. Process the image through the Lambda moderation workflow.
5. Analyze the image using Amazon Rekognition.
6. Apply the moderation decision policy.
7. Store the moderation result in S3.
8. Query stored moderation records using Athena.
9. Display the available results and analytics in the dashboard.

AWS Cloud Mode requires valid AWS configuration and permissions.

## 10. AWS Configuration

The AWS deployment configuration is documented in the `aws/` and `aws_lambda/` directories.

The project uses the following AWS resources:

| Resource | Purpose |
|---|---|
| S3 Bucket | Image and result storage |
| Lambda Function | Serverless moderation processing |
| Rekognition | Image moderation analysis |
| IAM Role and Policies | Service permissions |
| Athena Database | Moderation data queries |
| Glue Data Catalog | Table metadata |

### Configuration Information

The development configuration uses:

- AWS Region: `ap-south-1` (Mumbai)
- S3 Bucket: `image-moderation-pipeline-2026-unique`
- Athena Database: `image_moderation_db`
- Athena Table: `moderation_results`
- Lambda Function: `ImageModerationProcessor`

These are project development resource identifiers. Your AWS configuration must match the resources actually present in your account.

For additional configuration details, refer to:

- `aws/README.md`
- `aws/athena_setup.sql`
- `aws_lambda/handler.py`
- `aws_lambda/rekognition_policy.py`

## 11. Running Tests

The project uses Pytest for automated testing.

Activate the virtual environment and run:

```bash
python -m pytest -v
```

The test suite covers application components, including:

- Image validation.
- Moderation decision logic.
- Local database operations.
- AWS adapter behavior.
- AWS Lambda handler behavior.
- Application components.

Tests should be run before submitting changes or preparing a new deployment.

## 12. Security Considerations

Security is important when handling uploaded images and cloud resources.

- Never hardcode AWS credentials in Python files.
- Keep `.env` out of version control.
- Use IAM roles and appropriately scoped permissions.
- Avoid granting unnecessary access to S3 buckets.
- Keep uploaded images and moderation records protected.
- Review AWS resource permissions regularly.
- Do not publish confidential configuration or user-uploaded images.

## 13. Limitations

- Moderation results depend on the capabilities and thresholds of the underlying model or service.
- Automated moderation cannot guarantee perfect classification.
- Borderline results may require human review.
- AWS service usage may incur charges depending on usage and account eligibility.
- Public hosting of the Streamlit dashboard is a separate deployment step.

## 14. Project Status

| Component | Status |
|---|---|
| Streamlit Dashboard | Implemented |
| Local Execution Mode | Implemented |
| AWS Cloud Mode | Implemented |
| Amazon S3 Integration | Implemented |
| AWS Lambda Integration | Implemented |
| Amazon Rekognition Integration | Implemented |
| Amazon Athena Integration | Implemented |
| Moderation Decision Policy | Implemented |
| Automated Tests | Implemented |
| Public Dashboard Hosting | Pending |

## 15. Future Improvements

- Public hosting of the Streamlit dashboard.
- Enhanced moderation analytics.
- Additional moderation policy configurations.
- Improved monitoring and operational logging.
- Expanded test coverage.
- Further optimization of cloud processing.

## 16. Acknowledgements

This project demonstrates the integration of artificial intelligence and cloud computing for automated image moderation.

It combines local AI inference, serverless computing, object storage, image moderation, and cloud-based data analytics using Python and Amazon Web Services.

---

**Repository:** https://github.com/Avinxsh-007/AWS-Image-Moderation

**Project:** Cloud-Based Automated Image Moderation Pipeline Using AWS Rekognition
