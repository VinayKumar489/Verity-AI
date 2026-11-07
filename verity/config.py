"""
verity/config.py
~~~~~~~~~~~~~~~~
Loads configs/default.yaml and exposes a typed, singleton Settings object.
Env vars override YAML values using pydantic-settings field aliases.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Project root (the directory that contains this file's parent package) ─────
_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_YAML = _ROOT / "configs" / "default.yaml"


# ── Sub-models (mirror the YAML structure exactly) ────────────────────────────

class LLMConfig(BaseModel):
    model: str = "gemini-2.0-flash"
    temperature: float = 0.0
    max_output_tokens: int = 8192
    cache_dir: str = "cache/gemini"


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


class TemporalConfig(BaseModel):
    staleness_threshold_days: int = 365


# ── Top-level settings (env vars take priority over YAML) ─────────────────────

class Settings(BaseSettings):
    """
    Runtime configuration for Verity AI.

    Priority (highest → lowest):
      1. Environment variables  (e.g. GEMINI_API_KEY)
      2. configs/default.yaml
      3. Field defaults
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Sensitive – from .env only, never from YAML
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")

    # Structural config – populated from YAML in get_settings()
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


def _load_yaml(path: Path = _DEFAULT_YAML) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@lru_cache(maxsize=1)
def get_settings(yaml_path: str | None = None) -> Settings:
    """Return the singleton Settings, merging YAML values then env-vars."""
    raw = _load_yaml(Path(yaml_path) if yaml_path else _DEFAULT_YAML)
    return Settings.model_validate(raw)
