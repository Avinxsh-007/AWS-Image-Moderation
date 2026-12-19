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

Streamlit Dashboard → Local Moderation Engine → Local Database → Analytics Dashboard

### AWS Cloud Mode

Streamlit Dashboard → Amazon S3 → AWS Lambda → Amazon Rekognition → Amazon S3 Results → Amazon Athena → Dashboard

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

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies.
4. Configure environment variables using `.env.example`.
5. Start the Streamlit application.

```bash
git clone https://github.com/Avinxsh-007/AWS-Image-Moderation.git
cd AWS-Image-Moderation
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
streamlit run app.py
```

## AWS Configuration

Refer to the `aws/` directory for AWS configuration, Lambda deployment instructions and Athena setup.

Do not commit AWS credentials or `.env` files to GitHub.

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

## License

Add your chosen open-source license here before presenting the repository as an open-source project.
