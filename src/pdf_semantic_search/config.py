"""Centralised configuration loaded from environment / .env file."""
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", populate_by_name=True)

    # ── Diagnostics ──────────────────────────────────────────────────────────
    debug: bool = False
    log_path: str | None = None

    # ── Qdrant ────────────────────────────────────────────────────────────────
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_grpc_port: int = 6334
    qdrant_collection: str = "pdf_chunks"

    # ── Offline / local-only mode ─────────────────────────────────────────────
    # When True, both dense and sparse embedders refuse to download models from
    # the internet and will raise an error if the model is not already cached.
    # Set via env var ONLY_OFFLINE_MODELS=true (or EMBEDDING_LOCAL_FILES_ONLY=true).
    embedding_local_files_only: bool = Field(
        default=False,
        validation_alias=AliasChoices("ONLY_OFFLINE_MODELS", "EMBEDDING_LOCAL_FILES_ONLY"),
    )

    # ── Dense embeddings ──────────────────────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384
    # Name of the dense vector field inside the Qdrant collection.
    dense_vector_name: str = "dense"

    # ── Sparse embeddings (SPLADE++ via fastembed, runs locally) ──────────────
    # Model is downloaded once on first use and cached locally.
    sparse_embedding_model: str = "prithivida/Splade_PP_en_v1"
    # Name of the sparse vector field inside the Qdrant collection.
    sparse_vector_name: str = "sparse"

    # ── Ingestion ─────────────────────────────────────────────────────────────
    default_chunk_size: int = 512
    default_chunk_overlap: int = 64


# Singleton — import this everywhere
settings = Settings()
