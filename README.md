# Cloud-Based Automated Image Moderation Pipeline Using AWS Rekognition

<p align="center">
  <strong>An AI-powered, dual-mode image moderation platform built with Python, Streamlit, and Amazon Web Services.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" />
  <img src="https://img.shields.io/badge/AWS-Cloud%20Integration-orange?logo=amazonaws" />
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch" />
  <img src="https://img.shields.io/badge/Testing-Pytest-green?logo=pytest" />
  <img src="https://img.shields.io/badge/Deployment-AWS%20EC2-orange?logo=amazonec2" />
  <img src="https://img.shields.io/badge/Status-Deployed-success" />
</p>

---

## 1. Live Demo

<p align="center">
  <a href="https://existence-mumbai-exclusive-pulled.trycloudflare.com">
    <img src="https://img.shields.io/badge/OPEN-LIVE%20DASHBOARD-success?style=for-the-badge&logo=streamlit" />
  </a>
</p>

**Live Application:** https://existence-mumbai-exclusive-pulled.trycloudflare.com

The application is hosted on Amazon EC2 and made publicly accessible through Cloudflare Quick Tunnel.

**Deployment information:**
- Hosting: Amazon EC2
- Operating System: Ubuntu
- Application Server: Streamlit
- Public Access: Cloudflare Quick Tunnel
- Background Process Management: systemd

> **Important:** This is a temporary Cloudflare Quick Tunnel URL. It may change if the tunnel restarts. The EC2 instance must remain running for the application to be accessible. The public demonstration does not currently implement user authentication or individual user data separation. Visitors may be able to view shared moderation history and analytics. Do not upload confidential or sensitive images.

---

## 2. Project Overview

The **Cloud-Based Automated Image Moderation Pipeline Using AWS Rekognition** is an image moderation platform designed to analyze uploaded images, identify potentially inappropriate content, and generate moderation decisions through an interactive dashboard.

The application supports two execution modes:

**Local Mode**
- Performs image analysis using a locally hosted Vision Transformer (ViT) model.
- Stores moderation history using SQLite.
- Allows image moderation without depending on the AWS cloud pipeline.

**AWS Cloud Mode**
- Uses Amazon S3 for image and result storage.
- Uses AWS Lambda for event-driven processing.
- Uses Amazon Rekognition for image moderation analysis.
- Applies a configurable moderation decision policy.
- Stores moderation records in Amazon S3.
- Uses Amazon Athena and AWS Glue Data Catalog for querying and analytics.

The system classifies moderation results into three categories:

| Decision | Description |
|---|---|
| SAFE | No configured moderation condition was triggered. |
| FLAGGED | The result meets the configured criteria for flagging. |
| REVIEW | The result requires additional attention or manual review. |

The primary objective is to demonstrate how artificial intelligence, serverless computing, cloud storage, and data analytics can be integrated into a practical automated image moderation system.

---

## 3. Key Features

- Dual execution modes: Local and AWS Cloud.
- Interactive Streamlit dashboard.
- Image upload and automated moderation.
- Configurable moderation decision thresholds.
- SAFE, FLAGGED, and REVIEW classifications.
- Local AI inference using a Vision Transformer model.
- Cloud-based moderation using Amazon Rekognition.
- Image storage using Amazon S3.
- Event-driven processing using AWS Lambda.
- Moderation result storage in Amazon S3.
- Queryable moderation history using Amazon Athena.
- AWS Glue Data Catalog integration.
- Local SQLite-based history.
- Interactive charts and analytics.
- Automated testing using Pytest.
- Deployment on Amazon EC2.
- Public dashboard access through Cloudflare Quick Tunnel.
- Background application and tunnel management using systemd.

---

## 4. System Architecture

### 4.1 Local Architecture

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

### 4.2 AWS Cloud Architecture

AWS Cloud Mode uses AWS services for image processing, moderation, storage, and analytics.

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
                  uploads/
                      |
                      v
                 AWS LAMBDA
                      |
                      v
             AMAZON REKOGNITION
                      |
                      v
          MODERATION DECISION POLICY
                      |
                      v
              MODERATION RESULT
                      |
                      v
                 AMAZON S3
                  results/
                      |
                      v
              AWS GLUE CATALOG
                      |
                      v
               AMAZON ATHENA
                      |
                      v
             STREAMLIT DASHBOARD
                HISTORY & ANALYTICS
```

**AWS IAM** manages permissions and access between the application and AWS services.

### 4.3 Deployment Architecture

The Streamlit application is hosted on Amazon EC2 and exposed through Cloudflare Quick Tunnel.

```text
             EXTERNAL USER
                    |
                    v
              PUBLIC HTTPS URL
                    |
                    v
             CLOUDFLARE TUNNEL
                    |
                    v
               AMAZON EC2
                    |
                    v
           STREAMLIT DASHBOARD
                    |
                    v
              AWS CLOUD SERVICES
```

The Streamlit application and Cloudflare Tunnel are managed as independent background systemd services.

---

## 5. Technology Stack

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
| Cloud Hosting | Amazon EC2 |
| Operating System | Ubuntu |
| Public Access | Cloudflare Quick Tunnel |
| Process Management | systemd |

---

## 6. AWS Services and Responsibilities

### Amazon S3

Amazon S3 stores uploaded images and generated moderation result records.

Project storage prefixes:

- `uploads/` – Uploaded images.
- `results/` – Moderation result JSON records.
- `athena-results/` – Athena query output.

### AWS Lambda

AWS Lambda executes the serverless moderation processing workflow.

Responsibilities include:

- Processing S3 image-upload events.
- Calling Amazon Rekognition.
- Applying the moderation decision policy.
- Generating moderation result records.
- Storing moderation results in Amazon S3.

### Amazon Rekognition

Amazon Rekognition analyzes uploaded images using its content moderation detection capability.

The application uses moderation labels and confidence values as inputs to its configurable moderation decision policy.

### Amazon Athena

Amazon Athena queries moderation records stored in Amazon S3.

It supports moderation history and analytical queries through the configured Glue Data Catalog.

### AWS Glue Data Catalog

AWS Glue Data Catalog maintains metadata describing the moderation records so that Amazon Athena can query them.

### AWS IAM

AWS IAM manages permissions between the application and AWS resources.

The project uses IAM roles and policies to control access to services such as S3, Lambda, Rekognition, and Athena.

### Amazon EC2

Amazon EC2 hosts the deployed Streamlit dashboard and provides the runtime environment for the application.

### Cloudflare Quick Tunnel

Cloudflare Quick Tunnel provides public HTTPS access to the EC2-hosted dashboard without requiring a separately purchased domain.

---

## 7. Moderation Decision Policy

The application uses a configurable decision policy to categorize moderation results.

| Decision | Purpose |
|---|---|
| SAFE | No configured moderation condition was triggered. |
| FLAGGED | A configured moderation condition was met. |
| REVIEW | Additional verification is recommended. |

The decision policy uses configurable thresholds rather than treating every model prediction as an absolute conclusion.

The AWS moderation policy is implemented in:

`aws_lambda/rekognition_policy.py`

**Important:** Amazon Rekognition moderation results are automated predictions. A SAFE decision does not guarantee that an image is harmless or appropriate in every context. Borderline results may require human review.

---

## 8. Dashboard Screenshots

The following screenshots demonstrate the deployed application's interface and functionality.

### 8.1 Main Dashboard

The main dashboard provides an overview of image moderation activity and the available application features.

![Main Dashboard](docs/screenshots/dashboard.png)

### 8.2 Image Upload

Users can upload images through the dashboard for moderation analysis.

![Image Upload](docs/screenshots/upload.png)

### 8.3 Moderation Results

The application presents moderation decisions and the associated analysis information.

![Moderation Results](docs/screenshots/moderation-results.png)

### 8.4 Analytics and History

The dashboard provides access to moderation history and analytical visualizations.

![Analytics Dashboard](docs/screenshots/analytics.png)

---

## 9. Project Folder Structure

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
│   ├── architecture/
│   └── screenshots/
│       ├── dashboard.png
│       ├── upload.png
│       ├── moderation-results.png
│       └── analytics.png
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

---

## 10. Installation and Setup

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

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

Install optional AWS development dependencies if required:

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

---

## 11. Execution Modes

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

---

## 12. AWS Configuration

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
| EC2 Instance | Dashboard hosting |

### Development Configuration

- AWS Region: `ap-south-1` (Mumbai)
- S3 Bucket: `image-moderation-pipeline-2026-unique`
- Athena Database: `image_moderation_db`
- Athena Table: `moderation_results`
- Lambda Function: `ImageModerationProcessor`

These are project development resource identifiers. The AWS configuration must match the resources actually present in the AWS account.

For additional configuration details, refer to:

- `aws/README.md`
- `aws/athena_setup.sql`
- `aws_lambda/handler.py`
- `aws_lambda/rekognition_policy.py`

---

## 13. Deployment

The Streamlit dashboard is deployed on an Amazon EC2 instance running Ubuntu.

### Deployment Components

- Amazon EC2 hosts the application.
- Python virtual environment manages application dependencies.
- Streamlit serves the dashboard.
- systemd manages the application as a background service.
- Cloudflare Quick Tunnel exposes the dashboard through a public HTTPS URL.

### Background Services

Two systemd services are configured:

| Service | Responsibility |
|---|---|
| `image-moderation.service` | Runs the Streamlit dashboard |
| `cloudflared-quick.service` | Maintains the Cloudflare tunnel |

Both services are configured to start automatically when the EC2 instance boots.

### Deployment Notes

- The EC2 instance must remain running for the demo to be available.
- The temporary Cloudflare URL may change if the tunnel restarts.
- Closing local computer terminals or disconnecting an SSM session does not stop the EC2-hosted services.
- The current public demo is intended for educational and project demonstration purposes rather than production use.

---

## 14. Running Tests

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

---

## 15. Security Considerations

Security is important when handling uploaded images and cloud resources.

- Never hardcode AWS credentials in Python files.
- Keep `.env` out of version control.
- Use IAM roles and appropriately scoped permissions.
- Avoid granting unnecessary access to S3 buckets.
- Keep uploaded images and moderation records protected.
- Review AWS resource permissions regularly.
- Do not publish confidential configuration or user-uploaded images.

### Public Demo Considerations

The current demonstration dashboard is publicly accessible through its URL and does not implement individual user authentication or separate user histories.

Visitors may be able to view shared moderation information and analytics.

The public demo should not be used to process confidential, personal, or sensitive images.

---

## 16. Limitations

- Moderation results depend on the capabilities and thresholds of the underlying model or service.
- Automated moderation cannot guarantee perfect classification.
- Borderline results may require human review.
- AWS service usage may incur charges depending on usage and account eligibility.
- The public demonstration uses a temporary Cloudflare Quick Tunnel URL.
- Individual user authentication and data isolation are not currently implemented.
- Public demonstration availability depends on the EC2 instance and tunnel connection remaining operational.

---

## 17. Project Status

| Component | Status |
|---|---|
| Streamlit Dashboard | Implemented |
| Local Execution Mode | Implemented |
| AWS Cloud Mode | Implemented |
| Amazon S3 Integration | Implemented |
| AWS Lambda Integration | Implemented |
| Amazon Rekognition Integration | Implemented |
| Amazon Athena Integration | Implemented |
| AWS Glue Data Catalog | Configured |
| Moderation Decision Policy | Implemented |
| Automated Tests | Implemented |
| Amazon EC2 Deployment | Deployed |
| Cloudflare Public Access | Deployed |

---

## 18. Future Improvements

- Authentication and role-based access.
- Individual user data separation.
- Permanent custom-domain deployment.
- Enhanced moderation analytics.
- Additional moderation policy configurations.
- Improved monitoring and operational logging.
- Expanded test coverage.
- Further optimization of cloud processing.

---

## 19. Acknowledgements

This project demonstrates the integration of artificial intelligence and cloud computing for automated image moderation.

It combines local AI inference, serverless computing, object storage, image moderation, and cloud-based data analytics using Python and Amazon Web Services.

---

## Repository Information

**GitHub Repository:** [AWS-Image-Moderation](https://github.com/Avinxsh-007/AWS-Image-Moderation)

**Project Title:** Cloud-Based Automated Image Moderation Pipeline Using AWS Rekognition

**Live Demo:** [Open Dashboard](https://existence-mumbai-exclusive-pulled.trycloudflare.com)
