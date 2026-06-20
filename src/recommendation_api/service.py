import json
import re
import unicodedata
import uuid
from typing import Any

from recommendation_api.embeddings import embed_dense, embed_sparse
from recommendation_api.models import (
    DocumentRecord,
    JsonMapping,
    RecommendationHit,
    RecommendationResponse,
    SearchHit,
)
from recommendation_api.qdrant_store import all_documents, hybrid_search, upsert_documents

STOPWORDS = {
    "algo",
    "como",
    "con",
    "documento",
    "elemento",
    "items",
    "para",
    "parecidas",
    "parecido",
    "quiero",
    "relacionado",
    "relacionadas",
    "relacionados",
    "similar",
    "similares",
    "sobre",
    "tema",
    "tiene",
    "tienen",
}

TITLE_KEYS = ("title", "name", "nombre", "label", "titulo", "id")


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char)).lower()


def tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-zA-Z0-9]+", normalize(text))
        if len(token) > 2 and token not in STOPWORDS
    ]


def parse_json(raw: bytes) -> Any:
    text = raw.decode("utf-8-sig").strip()
    if not text:
        raise ValueError("JSON file is empty")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def _value_at(value: Any, path: str | None) -> Any:
    if not path:
        return value
    current = value
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return None
    return current


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(filter(None, (_text(item) for item in value)))
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _records(data: Any, mapping: JsonMapping) -> list[Any]:
    if mapping.items_path:
        selected = _value_at(data, mapping.items_path)
        if not isinstance(selected, list):
            raise ValueError(f"items_path '{mapping.items_path}' does not point to a JSON array")
        return selected
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        arrays = [value for value in data.values() if isinstance(value, list)]
        record_arrays = [value for value in arrays if not value or isinstance(value[0], dict)]
        if len(record_arrays) == 1:
            return record_arrays[0]
        if len(record_arrays) > 1:
            raise ValueError("Multiple arrays found; provide mapping.items_path")
        return [data]
    return [data]


def _first_title(record: Any, mapping: JsonMapping, position: int) -> str:
    if mapping.title_field:
        title = _text(_value_at(record, mapping.title_field))
        if title:
            return title
    if isinstance(record, dict):
        for key in TITLE_KEYS:
            title = _text(record.get(key))
            if title:
                return title
    return f"Item {position + 1}"


def _content(record: Any, mapping: JsonMapping, title: str) -> str:
    if not mapping.content_fields:
        return _text(record)
    sections = [f"Title: {title}"]
    for field in mapping.content_fields:
        value = _text(_value_at(record, field))
        if value:
            sections.append(f"{field}: {value}")
    if len(sections) == 1:
        raise ValueError("None of mapping.content_fields were found in a record")
    return "\n".join(sections)


def _metadata(record: Any, mapping: JsonMapping) -> dict[str, Any]:
    return {
        field: value
        for field in mapping.metadata_fields
        if (value := _value_at(record, field)) is not None
    }


def documents_from_json(
    data: Any, source: str, mapping: JsonMapping | None = None
) -> list[DocumentRecord]:
    mapping = mapping or JsonMapping()
    documents: list[DocumentRecord] = []
    for position, record in enumerate(_records(data, mapping)):
        title = _first_title(record, mapping, position)
        content = _content(record, mapping, title)
        if not content:
            continue
        explicit_id = _text(_value_at(record, mapping.id_field)) if mapping.id_field else ""
        identity = explicit_id or f"{position}:{title}:{content[:300]}"
        identifier = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{identity}")
        )
        documents.append(
            DocumentRecord(
                id=identifier,
                title=title,
                content=content,
                source=source,
                metadata=_metadata(record, mapping),
                position=position,
            )
        )
    return documents


def load_json(
    raw: bytes, collection_name: str, source: str, mapping: JsonMapping | None = None
) -> int:
    documents = documents_from_json(parse_json(raw), source, mapping)
    if not documents:
        raise ValueError("No JSON records could be converted to searchable documents")
    texts = [document.content for document in documents]
    return upsert_documents(collection_name, documents, embed_dense(texts), embed_sparse(texts))


def search(question: str, collection_name: str, limit: int) -> list[SearchHit]:
    return hybrid_search(
        collection_name,
        embed_dense([question])[0],
        embed_sparse([question])[0],
        limit,
    )


def find_item(query: str, documents: list[DocumentRecord]) -> DocumentRecord | None:
    query_terms = set(tokens(query))
    normalized_query = normalize(query)
    best: tuple[float, DocumentRecord] | None = None

    for document in documents:
        title_terms = set(tokens(document.title))
        if not title_terms:
            continue
        normalized_title = normalize(document.title)
        if normalized_title == normalized_query:
            return document
        overlap = len(query_terms & title_terms)
        score = overlap / len(title_terms)
        if normalized_title in normalized_query or normalized_query in normalized_title:
            score += 1.0
        if overlap >= 2 and (best is None or score > best[0]):
            best = (score, document)

    return best[1] if best and best[0] >= 0.45 else None


def shared_terms(left: str, right: str, limit: int = 5) -> list[str]:
    right_terms = set(tokens(right))
    result: list[str] = []
    for token in tokens(left):
        if token in right_terms and token not in result:
            result.append(token)
        if len(result) == limit:
            break
    return result


def justification(query: str, context: str, item: str | None, hit: SearchHit) -> str:
    shared = shared_terms(context, hit.content)
    if shared and item:
        terms = ", ".join(shared)
        return f"Similar a {item} por cercania semantica y terminos compartidos: {terms}."
    if shared:
        terms = ", ".join(shared)
        return f"Relacionado con la consulta por terminos presentes en el contenido: {terms}."
    if item:
        return f"Similar a {item} por cercania semantica entre sus contenidos."
    return f"Relacionado semanticamente con la consulta: {query}."


def ranking_score(context: str, hit: SearchHit) -> float:
    context_terms = set(tokens(context))
    shared_content = len(context_terms & set(tokens(hit.content)))
    shared_title = len(context_terms & set(tokens(hit.title)))
    return hit.score + min(shared_content * 0.015, 0.25) + min(shared_title * 0.05, 0.2)


def recommend(question: str, collection_name: str, limit: int) -> RecommendationResponse:
    documents = all_documents(collection_name)
    matched = find_item(question, documents)
    context = matched.content if matched else question
    candidates = search(context, collection_name, max(50, limit + 10))

    ranked = [
        RecommendationHit(
            **hit.model_dump(),
            ranking_score=ranking_score(context, hit),
            justification=justification(question, context, matched.title if matched else None, hit),
        )
        for hit in candidates
        if not matched or hit.id != matched.id
    ]
    ranked.sort(key=lambda hit: hit.ranking_score, reverse=True)

    return RecommendationResponse(
        query=question,
        collection=collection_name,
        matched_item=matched.title if matched else None,
        mode="item" if matched else "free_text",
        results=ranked[:limit],
    )
