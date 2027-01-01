from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Values from the environment or the .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # not "localhost": Windows tries IPv6 first, which adds two seconds to every request
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: str | None = None

    groq_api_key: SecretStr | None = None
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"
    # with less thinking, models got questions like "can I apply if I own a motorcycle?" wrong
    llm_reasoning_effort: str = "medium"
