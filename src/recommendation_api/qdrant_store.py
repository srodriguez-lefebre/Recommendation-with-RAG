from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Fusion,
    FusionQuery,
    PointStruct,
    Prefetch,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from recommendation_api.models import MatterDocument, SearchHit
from recommendation_api.settings import get_settings


@lru_cache
def client() -> QdrantClient:
    return QdrantClient(url=get_settings().QDRANT_URL)


def health_check() -> bool:
    try:
        client().get_collections()
        return True
    except Exception:
        return False


def list_collections() -> list[str]:
    return [collection.name for collection in client().get_collections().collections]


def delete_collection(collection_name: str) -> bool:
    if not client().collection_exists(collection_name):
        return False
    client().delete_collection(collection_name)
    return True


def ensure_collection(collection_name: str, vector_size: int) -> None:
    if client().collection_exists(collection_name):
        return
    client().create_collection(
        collection_name=collection_name,
        vectors_config={"dense": VectorParams(size=vector_size, distance=Distance.COSINE)},
        sparse_vectors_config={"sparse": SparseVectorParams()},
    )


def upsert_documents(
    collection_name: str,
    documents: list[MatterDocument],
    dense_vectors: list[list[float]],
    sparse_vectors: list[tuple[list[int], list[float]]],
) -> int:
    if not documents:
        return 0
    ensure_collection(collection_name, len(dense_vectors[0]))

    points = [
        PointStruct(
            id=document.id,
            vector={
                "dense": dense,
                "sparse": SparseVector(indices=sparse[0], values=sparse[1]),
            },
            payload=document.model_dump(),
        )
        for document, dense, sparse in zip(documents, dense_vectors, sparse_vectors)
    ]

    batch_size = get_settings().QDRANT_BATCH_SIZE
    for start in range(0, len(points), batch_size):
        client().upsert(collection_name=collection_name, points=points[start : start + batch_size])
    return len(points)


def hybrid_search(
    collection_name: str,
    dense_vector: list[float],
    sparse_vector: tuple[list[int], list[float]],
    limit: int,
) -> list[SearchHit]:
    if not client().collection_exists(collection_name):
        raise ValueError(f"Collection '{collection_name}' does not exist")

    response = client().query_points(
        collection_name=collection_name,
        prefetch=[
            Prefetch(query=dense_vector, using="dense", limit=limit * 2),
            Prefetch(
                query=SparseVector(indices=sparse_vector[0], values=sparse_vector[1]),
                using="sparse",
                limit=limit * 2,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=limit,
        with_payload=True,
    )
    return [
        SearchHit(**MatterDocument.model_validate(point.payload).model_dump(), score=point.score)
        for point in response.points
        if point.payload
    ]


def all_documents(collection_name: str) -> list[MatterDocument]:
    if not client().collection_exists(collection_name):
        raise ValueError(f"Collection '{collection_name}' does not exist")

    documents: list[MatterDocument] = []
    offset = None
    while True:
        points, offset = client().scroll(
            collection_name=collection_name,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        documents.extend(
            MatterDocument.model_validate(point.payload) for point in points if point.payload
        )
        if offset is None:
            break
    return documents
