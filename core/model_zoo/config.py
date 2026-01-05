# config.py
import os
from dotenv import load_dotenv


class AzureSTTConfig:
    def __init__(self):
        self.endpoint = os.getenv("AZURE_STT_OPENAI_ENDPOINT")
        self.api_key = os.getenv("AZURE_STT_OPENAI_API_KEY")
        self.deployment = os.getenv("AZURE_STT_OPENAI_DEPLOYMENT")
        self.api_version = os.getenv("AZURE_STT_OPENAI_API_VERSION", "2025-03-01-preview")

        self._validate()

    def _validate(self):
        missing = []
        if not self.endpoint:
            missing.append("AZURE_STT_OPENAI_ENDPOINT")
        if not self.api_key:
            missing.append("AZURE_STT_OPENAI_API_KEY")
        if not self.deployment:
            missing.append("AZURE_STT_OPENAI_DEPLOYMENT")

        if missing:
            raise EnvironmentError(
                "Missing Azure STT env vars: " + ", ".join(missing)
            )


class AzureGPT4OConfig:
    def __init__(self):
        self.endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        self.api_key = os.getenv("AZURE_OPENAI_API_KEY")
        self.deployment = os.getenv("AZURE_GPT4O_DEPLOYMENT")
        self.api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
        self._validate()

    def _validate(self):
        missing = []
        if not self.endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not self.api_key:
            missing.append("AZURE_OPENAI_API_KEY")
        if not self.deployment:
            missing.append("AZURE_GPT4O_DEPLOYMENT")

        if missing:
            raise EnvironmentError(
                "Missing Azure GPT-4o env vars: " + ", ".join(missing)
            )


class AppConfig:
    def __init__(self):
        load_dotenv()
        self.azure_stt = AzureSTTConfig()
        self.azure_gpt4o = AzureGPT4OConfig()