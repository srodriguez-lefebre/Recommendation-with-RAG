from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding

from recommendation_api.settings import get_settings


@lru_cache
def dense_model() -> TextEmbedding:
    settings = get_settings()
    return TextEmbedding(model_name=settings.DENSE_EMBEDDING_MODEL)


@lru_cache
def sparse_model() -> SparseTextEmbedding:
    settings = get_settings()
    return SparseTextEmbedding(model_name=settings.SPARSE_EMBEDDING_MODEL)


def embed_dense(texts: list[str]) -> list[list[float]]:
    return [embedding.tolist() for embedding in dense_model().embed(texts)]


def embed_sparse(texts: list[str]) -> list[tuple[list[int], list[float]]]:
    return [
        (embedding.indices.tolist(), embedding.values.tolist())
        for embedding in sparse_model().embed(texts)
    ]
