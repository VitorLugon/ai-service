from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.prompts.ticket_classification import PromptStrategy

DEVELOPMENT_API_KEY = "development-only-key"


class Settings(BaseSettings):
    """Configurações gerais da aplicação."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    app_name: str = "AI Service"
    app_version: str = "0.1.0"
    environment: str = "development"
    internal_api_key: SecretStr = SecretStr(DEVELOPMENT_API_KEY)

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-5-mini"
    openai_rag_model: str = "gpt-5-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_cost_per_million_tokens_usd: Decimal = Decimal("0.02")
    openai_prompt_strategy: PromptStrategy = PromptStrategy.ONE_SHOT

    chroma_persist_directory: Path = Path(
        "data/chroma",
    )
    chroma_collection_name: str = "helpdesklite-knowledge-v1"
    chroma_schema_version: int = Field(
        default=1,
        gt=0,
    )
    rag_context_max_characters: int = Field(
        default=12_000,
        ge=1_000,
        le=100_000,
    )
    rag_chunk_size_characters: int = Field(
        default=2_000,
        ge=500,
        le=10_000,
    )
    rag_chunk_overlap_characters: int = Field(
        default=200,
        ge=0,
    )
    rag_question_max_characters: int = Field(
        default=2_000,
        ge=100,
        le=10_000,
    )
    rag_max_output_tokens: int = Field(
        default=800,
        ge=100,
        le=4_000,
    )

    @model_validator(mode="after")
    def validate_internal_api_key(self) -> "Settings":
        key = self.internal_api_key.get_secret_value().strip()
        if not key or (
            self.environment.strip().lower() != "development"
            and key == DEVELOPMENT_API_KEY
        ):
            raise ValueError(
                "Configure INTERNAL_API_KEY with a non-empty, private value "
                "outside development."
            )
        return self

    @model_validator(mode="after")
    def validate_rag_chunk_overlap(self) -> "Settings":
        if self.rag_chunk_overlap_characters >= self.rag_chunk_size_characters:
            raise ValueError(
                "rag_chunk_overlap_characters deve ser menor que "
                "rag_chunk_size_characters.",
            )

        return self


@lru_cache
def get_settings() -> Settings:
    """Retorna uma instância reutilizável das configurações."""

    return Settings()
