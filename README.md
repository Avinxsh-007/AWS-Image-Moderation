# Cloud-Based Automated Image Moderation Pipeline Using AWS Rekognition

A dual-mode image moderation platform combining local AI inference with a serverless AWS moderation pipeline. It provides image analysis, configurable moderation decisions, result storage, and an interactive Streamlit dashboard.

## Features

- Dual execution modes: Local and AWS Cloud.
- Image upload and moderation.
- SAFE, FLAGGED and REVIEW classification.
- Configurable moderation thresholds.
- Moderation history and analytics dashboard.
- AWS-based image processing using Amazon Rekognition.
- Serverless processing through AWS Lambda.
- Image and result storage using Amazon S3.
- Queryable moderation records using Amazon Athena.

## Architecture

### Local Mode

```text
User
  |
  v
Streamlit Dashboard
  |
  v
Local Moderation Engine
  |
  v
Local Database (SQLite)
  |
  v
Dashboard Analytics
```

### AWS Cloud Mode

```text
User
  |
  v
Streamlit Dashboard
  |
  v
Amazon S3 (Image Upload)
  |
  v
AWS Lambda
  |
  v
Amazon Rekognition
  |
  v
Amazon S3 (Moderation Results)
  |
  v
Amazon Athena
  |
  v
Streamlit Dashboard (Analytics)
```

The Local and AWS modes provide separate execution paths through the same dashboard.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend / Dashboard | Streamlit |
| Programming Language | Python |
| Cloud Storage | Amazon S3 |
| Serverless Processing | AWS Lambda |
| Image Moderation | Amazon Rekognition |
| Database / Analytics | Amazon Athena |
| Access Management | AWS IAM |
| Local Storage | SQLite |

## Execution Modes

### Local Mode
Runs image moderation locally using the configured local inference engine and local storage.

### AWS Cloud Mode
Uses AWS services for image processing and moderation. Requires an appropriately configured AWS account, IAM permissions and environment variables.

## Project Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Avinxsh-007/AWS-Image-Moderation.git
cd AWS-Image-Moderation
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a local `.env` file using `.env.example` as a reference and configure the settings required for your selected execution mode.

Do not commit `.env` to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## AWS Configuration

The AWS Cloud Mode requires an AWS account and appropriate IAM permissions.

The project uses the following AWS services:

- **Amazon S3:** Stores uploaded images and moderation results.
- **AWS Lambda:** Executes the serverless moderation workflow.
- **Amazon Rekognition:** Detects moderation-related labels.
- **Amazon Athena:** Queries stored moderation records.
- **AWS IAM:** Controls access to AWS resources.

Configuration templates, Lambda-related files, and Athena SQL instructions are available in the `aws/` and `aws_lambda/` directories.

Environment-specific settings should be configured locally using `.env.example` as a reference.

**Security:** Never upload AWS access keys, secret keys, or your `.env` file to GitHub.

## Project Status

The application supports Local Mode and AWS Cloud Mode. The Streamlit dashboard can switch between the two execution modes.

Public hosting and deployment status should be updated separately when completed.

## Limitations

Amazon Rekognition moderation results are automated predictions and should not be treated as a guarantee that an image is safe. Borderline cases may require human review.

## Future Improvements

- Public application hosting.
- Improved moderation analytics.
- Additional moderation policy configurations.
- Expanded automated testing.
