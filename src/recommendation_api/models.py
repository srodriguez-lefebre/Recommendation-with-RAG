from typing import Any

from pydantic import BaseModel, Field


class JsonMapping(BaseModel):
    items_path: str | None = None
    id_field: str | None = None
    title_field: str | None = None
    content_fields: list[str] = Field(default_factory=list)
    metadata_fields: list[str] = Field(default_factory=list)


class DocumentRecord(BaseModel):
    id: str
    title: str
    content: str
    source: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    position: int | None = None


class SearchHit(DocumentRecord):
    score: float


class RecommendationHit(SearchHit):
    ranking_score: float
    justification: str


class RecommendationResponse(BaseModel):
    query: str
    collection: str
    matched_item: str | None
    mode: str
    results: list[RecommendationHit]


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    collection: str = "documents"
    limit: int = Field(default=5, ge=1, le=50)


class LoadResponse(BaseModel):
    collection: str
    source: str
    documents_loaded: int


class HealthResponse(BaseModel):
    status: str
    qdrant: str
