from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile

from recommendation_api.models import (
    HealthResponse,
    LoadResponse,
    QueryRequest,
    RecommendationResponse,
    SearchHit,
)
from recommendation_api.qdrant_store import (
    delete_collection,
    health_check,
    list_collections,
)
from recommendation_api.service import load_json, recommend, search

app = FastAPI(
    title="Semantic Course Recommendation API",
    description="Local semantic recommendation POC using FastEmbed and Qdrant.",
    version="0.1.0",
)

data_router = APIRouter(prefix="/data", tags=["data"])
collection_router = APIRouter(prefix="/collections", tags=["collections"])


@app.get("/")
def root() -> dict[str, str]:
    return {"name": app.title, "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    qdrant_ok = health_check()
    return HealthResponse(
        status="ok" if qdrant_ok else "degraded",
        qdrant="ok" if qdrant_ok else "error",
    )


@collection_router.get("")
def collections() -> list[str]:
    return list_collections()


@collection_router.delete("/{collection_name}")
def remove_collection(collection_name: str) -> dict[str, str | bool]:
    return {"collection": collection_name, "deleted": delete_collection(collection_name)}


@data_router.post("/load-json", response_model=LoadResponse)
def load_json_document(
    file: Annotated[UploadFile, File(description="JSON or JSONL file")],
    collection: Annotated[str, Form(description="Target Qdrant collection")],
    source: Annotated[str | None, Form(description="Optional source label")] = None,
) -> LoadResponse:
    if not file.filename or not file.filename.lower().endswith((".json", ".jsonl")):
        raise HTTPException(status_code=422, detail="Only JSON or JSONL files are accepted")
    source_name = source or Path(file.filename).stem
    try:
        count = load_json(file.file.read(), collection, source_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return LoadResponse(collection=collection, source=source_name, documents_loaded=count)


@data_router.post("/search", response_model=list[SearchHit])
def search_data(body: QueryRequest) -> list[SearchHit]:
    try:
        return search(body.question, body.collection, body.limit)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@data_router.post("/recommend", response_model=RecommendationResponse)
def recommend_data(body: QueryRequest) -> RecommendationResponse:
    try:
        return recommend(body.question, body.collection, body.limit)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


app.include_router(collection_router)
app.include_router(data_router)
