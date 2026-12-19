"""Shared API and service schemas."""

from __future__ import annotations

from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class RoleType(str, Enum):
    system = "system"
    user = "user"
    assistant = "assistant"


class ModelProvider(str, Enum):
    openai = "openai"
    anthropic = "anthropic"
    huggingface = "huggingface"


class Message(BaseModel):
    role: RoleType
    content: str = Field(min_length=1, max_length=10000)


class TokenUsage(BaseModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class SourceChunk(BaseModel):
    text: str = Field(min_length=1)
    source: str = Field(min_length=1, max_length=512)
    score: float = Field(ge=0.0, le=1.0)
    chunk_index: int = Field(ge=0)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=4096)
    conversation_id: str = Field(default_factory=lambda: str(uuid4()), max_length=128)
    provider: ModelProvider = ModelProvider.anthropic
    model: str | None = Field(default=None, max_length=256)
    system_prompt: str | None = Field(default=None, max_length=4000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    use_rag: bool = True


class ChatResponse(BaseModel):
    conversation_id: str
    message: Message
    sources: list[SourceChunk] = Field(default_factory=list)
    usage: TokenUsage
    latency_ms: float = Field(ge=0)


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=200000)
    source_name: str = Field(default="manual-input", min_length=1, max_length=512)
    metadata: dict[str, Any] | None = None


class IngestResponse(BaseModel):
    source_name: str
    chunks_added: int = Field(ge=0)
    total_vectors: int = Field(ge=0)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4096)
    top_k: int = Field(default=5, ge=1, le=50)


class SearchResponse(BaseModel):
    query: str
    results: list[SourceChunk] = Field(default_factory=list)


class FineTuneRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(min_length=1, max_length=512)
    base_model: str | None = Field(default=None, max_length=256)
    epochs: int = Field(default=3, ge=1, le=50)
    batch_size: int = Field(default=4, ge=1, le=128)
    learning_rate: float = Field(default=2e-4, gt=0.0, le=1.0)
    lora_r: int = Field(default=16, ge=1, le=256)
    lora_alpha: int = Field(default=32, ge=1, le=512)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])


class FineTuneResponse(BaseModel):
    job_id: str
    status: str
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
    providers: dict[str, bool]
    vector_store_size: int = Field(ge=0)


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    details: Any | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class Token(BaseModel):
    access_token: str
    token_type: str


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    email: str
    password: str = Field(min_length=8)


class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    is_active: bool
    is_superuser: bool

    model_config = ConfigDict(from_attributes=True)
