"""IBM Cloud / Watson Machine Learning settings - read ONLY from environment variables (never hardcode keys)."""
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def require(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise EnvironmentError(
            f"Environment variable {name} is not set. Copy .env.example to .env and fill it in "
            f"(see docs/IBM_WATSON_GUIDE.md).")
    return v


WML_URL = os.getenv("WML_URL", "https://us-south.ml.cloud.ibm.com")      # region endpoint
SOFTWARE_SPEC = os.getenv("WML_SOFTWARE_SPEC", "runtime-24.1-py3.11")      # must match your sklearn version
MODEL_TYPE = os.getenv("WML_MODEL_TYPE", "scikit-learn_1.3")               # must match SOFTWARE_SPEC
SPACE_NAME = os.getenv("WML_SPACE_NAME", "employee-attrition-space")
MODEL_NAME = os.getenv("WML_MODEL_NAME", "employee-attrition-model")
DEPLOYMENT_NAME = os.getenv("WML_DEPLOYMENT_NAME", "employee-attrition-online")
IAM_URL = "https://iam.cloud.ibm.com/identity/token"


def credentials():
    from ibm_watsonx_ai import Credentials
    return Credentials(url=WML_URL, api_key=require("IBM_CLOUD_API_KEY"))
