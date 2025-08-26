"""Configuration management for RAG MS MARCO template.

This module handles all environment variable validation and provides
a centralized settings object for the application.
"""

import os
from typing import Optional

from pydantic import BaseSettings, Field, validator


class Settings(BaseSettings):
    """Application settings with environment variable validation."""
    
    # Data and Index Configuration
    hf_dataset_name: str = Field(default="microsoft/ms_marco", env="HF_DATASET_NAME")
    hf_dataset_config: str = Field(default="v2.1", env="HF_DATASET_CONFIG")
    hf_split_corpus: str = Field(default="train", env="HF_SPLIT_CORPUS")
    hf_split_queries: str = Field(default="validation", env="HF_SPLIT_QUERIES")
    corpus_sample_size: Optional[int] = Field(default=200000, env="CORPUS_SAMPLE_SIZE")
    
    # Embedding Configuration
    embed_model_name: str = Field(default="BAAI/bge-small-en-v1.5", env="EMBED_MODEL_NAME")
    
    # Index Backend Configuration
    index_backend: str = Field(default="qdrant", env="INDEX_BACKEND")
    qdrant_url: str = Field(default="http://qdrant:6333", env="QDRANT_URL")
    qdrant_api_key: Optional[str] = Field(default=None, env="QDRANT_API_KEY")
    collection_name: str = Field(default="msmarco_chunks_v21", env="COLLECTION_NAME")
    
    # LLM Configuration
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    openai_api_base: str = Field(default="http://nginx:8080/llm/v1", env="OPENAI_API_BASE")
    llm_model: str = Field(default="meta-llama/Meta-Llama-3.1-8B-Instruct", env="LLM_MODEL")
    max_output_tokens: int = Field(default=300, env="MAX_OUTPUT_TOKENS")
    temperature: float = Field(default=0.2, env="TEMPERATURE")
    
    # API and Controls Configuration
    auth_bearer_token: str = Field(..., env="AUTH_BEARER_TOKEN")
    topk_pre: int = Field(default=50, env="TOPK_PRE")
    topk_final: int = Field(default=5, env="TOPK_FINAL")
    use_bm25: bool = Field(default=True, env="USE_BM25")
    use_reranker: bool = Field(default=False, env="USE_RERANKER")
    max_context_tokens: int = Field(default=3000, env="MAX_CONTEXT_TOKENS")
    
    # Operational Configuration
    otel_exporter_otlp_endpoint: Optional[str] = Field(default=None, env="OTEL_EXPORTER_OTLP_ENDPOINT")
    prometheus_port: int = Field(default=9100, env="PROMETHEUS_PORT")
    log_level: str = Field(default="info", env="LOG_LEVEL")
    uvicorn_workers: int = Field(default=2, env="UVICORN_WORKERS")
    
    # Chunking Configuration
    chunk_size_chars: int = Field(default=1800, env="CHUNK_SIZE_CHARS")
    chunk_overlap_chars: int = Field(default=200, env="CHUNK_OVERLAP_CHARS")
    
    @validator('log_level')
    def validate_log_level(cls, v):
        """Validate log level is one of the standard levels."""
        valid_levels = {'debug', 'info', 'warning', 'error', 'critical'}
        if v.lower() not in valid_levels:
            raise ValueError(f'log_level must be one of {valid_levels}')
        return v.lower()
    
    @validator('index_backend')
    def validate_index_backend(cls, v):
        """Validate index backend is supported."""
        valid_backends = {'qdrant'}
        if v.lower() not in valid_backends:
            raise ValueError(f'index_backend must be one of {valid_backends}')
        return v.lower()
    
    @validator('temperature')
    def validate_temperature(cls, v):
        """Validate temperature is in valid range."""
        if not 0.0 <= v <= 2.0:
            raise ValueError('temperature must be between 0.0 and 2.0')
        return v
    
    @validator('topk_pre', 'topk_final')
    def validate_topk(cls, v):
        """Validate top-k values are positive."""
        if v <= 0:
            raise ValueError('top-k values must be positive integers')
        return v
    
    @validator('corpus_sample_size')
    def validate_corpus_sample_size(cls, v):
        """Validate corpus sample size if provided."""
        if v is not None and v <= 0:
            raise ValueError('corpus_sample_size must be a positive integer')
        return v
    
    class Config:
        """Pydantic config for case-insensitive environment variables."""
        case_sensitive = False
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance - loaded once at module import
settings = Settings()