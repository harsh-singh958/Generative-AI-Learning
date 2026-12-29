import os
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import HfApi

# Load token
load_dotenv(Path(".env"), override=True)

token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

if not token:
    raise ValueError("Token not found!")

# Test authentication
api = HfApi(token=token)

try:
    user = api.whoami()

    print("Authentication successful!")
    print("Username:", user["name"])

except Exception as e:
    print("Authentication failed!")
    print(type(e).__name__, str(e))