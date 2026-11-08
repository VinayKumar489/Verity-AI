"""
verity/config.py
~~~~~~~~~~~~~~~~
Loads configs/default.yaml and exposes a typed, singleton Settings object.
Priority hierarchy:
  1. Environment variables (e.g. GEMINI_API_KEY, TAVILY_API_KEY, DATABASE_URL,
     or nested overrides like RETRIEVAL__TOP_K, API__PORT)
  2. .env file located at the project root
  3. configs/default.yaml (or a custom YAML path)
  4. Field defaults in Python classes
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

# ── Project root (the directory that contains this file's parent package) ─────
_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_YAML = _ROOT / "configs" / "default.yaml"
_DEFAULT_ENV = _ROOT / ".env"


# ── Sub-models (mirror the YAML structure exactly) ────────────────────────────

class GroqLLMConfig(BaseModel):
    model: str = "openai/gpt-oss-20b"
    base_url: str = "https://api.groq.com/openai/v1"
    temperature: float = 0.0
    max_output_tokens: int = 8192
    timeout: float = 30.0
    cache_dir: str = "cache/groq"


class OllamaLLMConfig(BaseModel):
    model: str = "qwen3:4b-instruct-2507-q4_K_M"
    base_url: str = "http://localhost:11434"
    temperature: float = 0.0
    max_output_tokens: int = 4096
    timeout: float = 60.0
    cache_dir: str = "cache/ollama"


class LLMConfig(BaseModel):
    provider: str = "groq"
    model: str = "gemini-2.0-flash"
    temperature: float = 0.0
    max_output_tokens: int = 8192
    cache_dir: str = "cache/gemini"
    groq: GroqLLMConfig = Field(default_factory=GroqLLMConfig)
    ollama: OllamaLLMConfig = Field(default_factory=OllamaLLMConfig)


class IngestionConfig(BaseModel):
    chunk_size: int = 512
    chunk_overlap: int = 64


class RetrievalConfig(BaseModel):
    top_k: int = 20
    bm25_weight: float = 0.4
    dense_weight: float = 0.6


class RankingWeights(BaseModel):
    relevance: float = 0.5
    authority: float = 0.3
    recency: float = 0.2

    def model_post_init(self, __context: object) -> None:
        total = round(self.relevance + self.authority + self.recency, 6)
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"ranking weights must sum to 1.0, got {total}")


class EvidenceConfig(BaseModel):
    top_n_after_rerank: int = 5


class ChromaConfig(BaseModel):
    persist_directory: str = "chroma_db"
    collection_name: str = "verity_docs"


class VectorStoreConfig(BaseModel):
    embedding_dimension: int = 384
    index_type: str = "flat_ip"
    storage_path: str = "data/vector_store"
    default_top_k: int = 5


class EmbeddingConfig(BaseModel):
    model_name: str = "intfloat/multilingual-e5-small"
    batch_size: int = 32
    normalize_embeddings: bool = True
    device: str = "cpu"
    embedding_dim: int = 384


class NLIConfig(BaseModel):
    model_name: str = "cross-encoder/nli-deberta-v3-small"
    batch_size: int = 16
    max_length: int = 512
    device: str = "cpu"


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    title: str = "Verity AI API"
    version: str = "0.1.0"
    description: str = "Evidence-Aware Verification and Provenance Analysis System for LLM-Generated Answers"
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
        ]
    )


class TemporalConfig(BaseModel):
    staleness_threshold_days: int = 365


class SearchConfig(BaseModel):
    enabled: bool = False
    max_results: int = 5
    search_depth: str = "advanced"
    timeout: float = 10.0
    max_retries: int = 2
    min_local_similarity_threshold: float = 0.65
    tier_1_domains: list[str] = Field(default_factory=list)


class DatabaseConfig(BaseModel):
    persist_runs: bool = False
    echo: bool = False
    pool_size: int = 5
    max_overflow: int = 10
    pool_timeout: float = 10.0
    pool_recycle: int = 1800


class DecisionSettingsConfig(BaseModel):
    min_similarity_threshold: float = 0.40
    min_entailment_threshold: float = 0.50
    min_contradiction_threshold: float = 0.50
    min_reliability_score: float = 0.30
    allow_future_evidence: bool = False
    allow_superseded_evidence: bool = False
    high_severity_conflict_blocks_support: bool = True


# ── Top-level settings (env vars take priority over YAML) ─────────────────────

class Settings(BaseSettings):
    """
    Runtime configuration for Verity AI.

    Priority (highest -> lowest):
      1. Explicit keyword arguments on initialization
      2. Environment variables (e.g. GEMINI_API_KEY, DATABASE_URL)
      3. .env file in the project root
      4. configs/default.yaml
      5. Field defaults in Python classes
    """

    model_config = SettingsConfigDict(
        env_file=_DEFAULT_ENV,
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
        populate_by_name=True,
    )

    # Sensitive credentials – loaded from env / .env only, never stored in YAML
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")
    database_url: str = Field(default="", alias="DATABASE_URL")

    # Structural config – populated from YAML / defaults / env
    llm_provider: str | None = Field(default=None, alias="LLM_PROVIDER")
    ollama_base_url: str | None = Field(default=None, alias="OLLAMA_BASE_URL")
    ollama_model: str | None = Field(default=None, alias="OLLAMA_MODEL")

    llm: LLMConfig = Field(default_factory=LLMConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    ranking: RankingWeights = Field(default_factory=RankingWeights)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    allowed_gov_domains: list[str] = Field(default_factory=lambda: ["gov.in", "nic.in"])
    chroma: ChromaConfig = Field(default_factory=ChromaConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    nli: NLIConfig = Field(default_factory=NLIConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    temporal: TemporalConfig = Field(default_factory=TemporalConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    decision: DecisionSettingsConfig = Field(default_factory=DecisionSettingsConfig)

    def model_post_init(self, __context: object) -> None:
        if self.llm_provider:
            self.llm.provider = self.llm_provider
        if self.ollama_base_url:
            self.llm.ollama.base_url = self.ollama_base_url
        if self.ollama_model:
            self.llm.ollama.model = self.ollama_model

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_file = init_settings.init_kwargs.pop("_yaml_file", None)
        if yaml_file is None:
            yaml_file = _DEFAULT_YAML
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls, yaml_file=yaml_file),
        )


def _load_yaml(path: Path = _DEFAULT_YAML) -> dict:
    """Helper to load a raw dictionary from a YAML file."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@lru_cache(maxsize=1)
def get_settings(yaml_path: str | None = None) -> Settings:
    """Return the singleton Settings, merging env-vars, .env, YAML values, and defaults."""
    target_yaml = Path(yaml_path) if yaml_path else _DEFAULT_YAML
    return Settings(_yaml_file=target_yaml)
