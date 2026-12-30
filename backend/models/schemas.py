"""models/schemas.py — request models (responses are validated dicts built by core.*)."""
from __future__ import annotations
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    doc_filter: Optional[List[str]] = None
    top_k: int = Field(15, ge=1, le=20)
    mode: str = Field("auto", pattern="^(auto|focused|multi_doc)$")


class ExtractionType(str, Enum):
    risk = "risk"; revenue = "revenue"; dates = "dates"; entities = "entities"; claims = "claims"; custom = "custom"


class ExtractRequest(BaseModel):
    extraction_type: ExtractionType
    doc_filter: Optional[List[str]] = None
    custom_prompt: Optional[str] = Field(None, max_length=1000)
    scope: str = Field("top", pattern="^(top|full)$")
    top_k: int = Field(24, ge=4, le=60)


class CompareRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=500)
    doc_names: List[str] = Field(..., min_length=2, max_length=8)
    per_doc: int = Field(3, ge=1, le=6)


class VerifyRequest(BaseModel):
    claim: str = Field(..., min_length=5, max_length=1000)
    top_k: int = Field(12, ge=4, le=20)


class MemoRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=500)
    doc_filter: Optional[List[str]] = None
    top_k: int = Field(14, ge=4, le=30)


class EvalRequest(BaseModel):
    question_ids: Optional[List[str]] = None
    top_k: int = Field(15, ge=3, le=20)
    use_judge: bool = True
