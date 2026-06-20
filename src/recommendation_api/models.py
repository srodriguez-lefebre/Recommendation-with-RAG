from pydantic import BaseModel, Field


class MatterDocument(BaseModel):
    id: str
    name: str
    content: str
    source: str
    career: str | None = None
    document_type: str | None = None
    position: int | None = None


class SearchHit(MatterDocument):
    score: float


class RecommendationHit(SearchHit):
    ranking_score: float
    justification: str


class RecommendationResponse(BaseModel):
    query: str
    collection: str
    matched_subject: str | None
    mode: str
    results: list[RecommendationHit]


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    collection: str = "objetivos_curriculares_fing"
    limit: int = Field(default=5, ge=1, le=50)


class LoadResponse(BaseModel):
    collection: str
    source: str
    documents_loaded: int


class HealthResponse(BaseModel):
    status: str
    qdrant: str
