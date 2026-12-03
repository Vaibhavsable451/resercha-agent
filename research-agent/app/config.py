import json
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    groq_api_key: str = ""
    tavily_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    chroma_persist_directory: str = "./data/chroma"
    history_database_path: str = "./data/research-history.sqlite3"
    api_access_token: str = ""
    api_rate_limit_per_minute: int = Field(default=120, ge=1, le=10_000)
    research_cache_seconds: int = Field(default=300, ge=0, le=86_400)
    mcp_servers_json: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @field_validator("mcp_servers_json", mode="before")
    @classmethod
    def parse_mcp_servers(cls, value: Any) -> Any:
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as error:
                raise ValueError("MCP_SERVERS_JSON must be a JSON object") from error
        if not isinstance(value, dict):
            raise ValueError("MCP_SERVERS_JSON must be a JSON object")
        return value
