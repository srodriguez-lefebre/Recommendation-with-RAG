import json
import re
import unicodedata
import uuid
from typing import Any

from recommendation_api.embeddings import embed_dense, embed_sparse
from recommendation_api.models import (
    MatterDocument,
    RecommendationHit,
    RecommendationResponse,
    SearchHit,
)
from recommendation_api.qdrant_store import all_documents, hybrid_search, upsert_documents

STOPWORDS = {
    "algo",
    "asignatura",
    "carrera",
    "como",
    "computacion",
    "con",
    "curricular",
    "documento",
    "estudiante",
    "ingenieria",
    "materia",
    "objetivo",
    "objetivos",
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
    "unidad",
    "universidad",
}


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


def documents_from_json(data: Any, source: str) -> list[MatterDocument]:
    if isinstance(data, dict) and isinstance(data.get("materias"), list):
        career = _text(data.get("carrera")) or None
        document_type = _text(data.get("tipo_documento")) or None
        return [
            _curriculum_document(item, source, career, document_type, position)
            for position, item in enumerate(data["materias"])
            if isinstance(item, dict)
            and (_text(item.get("unidad_curricular")) or _text(item.get("objetivo_curricular")))
        ]

    records = data if isinstance(data, list) else [data]
    return [
        _generic_document(record, source, position)
        for position, record in enumerate(records)
        if _text(record)
    ]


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


def _curriculum_document(
    item: dict[str, Any],
    source: str,
    career: str | None,
    document_type: str | None,
    position: int,
) -> MatterDocument:
    name = _text(item.get("unidad_curricular")) or f"Materia {position + 1}"
    objectives = _text(item.get("objetivo_curricular"))
    content = "\n".join(filter(None, (f"Materia: {name}", objectives)))
    identifier = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{position}:{name}:{content[:300]}"))
    return MatterDocument(
        id=identifier,
        name=name,
        content=content,
        source=source,
        career=career,
        document_type=document_type,
        position=position,
    )


def _generic_document(record: Any, source: str, position: int) -> MatterDocument:
    content = _text(record)
    name = f"Record {position + 1}"
    if isinstance(record, dict):
        for key in ("title", "name", "nombre", "unidad_curricular", "id"):
            if record.get(key):
                name = _text(record[key])
                break
    identifier = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{position}:{name}:{content[:300]}"))
    return MatterDocument(
        id=identifier,
        name=name,
        content=content,
        source=source,
        position=position,
    )


def load_json(raw: bytes, collection_name: str, source: str) -> int:
    documents = documents_from_json(parse_json(raw), source)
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


def find_subject(query: str, documents: list[MatterDocument]) -> MatterDocument | None:
    query_terms = set(tokens(query))
    normalized_query = normalize(query)
    best: tuple[float, MatterDocument] | None = None

    for document in documents:
        title_terms = set(tokens(document.name))
        if not title_terms:
            continue
        normalized_title = normalize(document.name)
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


def justification(query: str, context: str, subject: str | None, hit: SearchHit) -> str:
    shared = shared_terms(context, hit.content)
    if shared and subject:
        terms = ", ".join(shared)
        return f"Similar a {subject} por cercania semantica y terminos compartidos: {terms}."
    if shared:
        terms = ", ".join(shared)
        return f"Relacionada con la consulta por terminos presentes en el programa: {terms}."
    if subject:
        return f"Similar a {subject} por cercania semantica entre los objetivos curriculares."
    return f"Relacionada semanticamente con la consulta: {query}."


def ranking_score(context: str, hit: SearchHit) -> float:
    context_terms = set(tokens(context))
    shared_content = len(context_terms & set(tokens(hit.content)))
    shared_title = len(context_terms & set(tokens(hit.name)))
    return hit.score + min(shared_content * 0.015, 0.25) + min(shared_title * 0.05, 0.2)


def recommend(question: str, collection_name: str, limit: int) -> RecommendationResponse:
    documents = all_documents(collection_name)
    matched = find_subject(question, documents)
    context = matched.content if matched else question
    candidates = search(context, collection_name, max(50, limit + 10))

    ranked = [
        RecommendationHit(
            **hit.model_dump(),
            ranking_score=ranking_score(context, hit),
            justification=justification(question, context, matched.name if matched else None, hit),
        )
        for hit in candidates
        if not matched or hit.id != matched.id
    ]
    ranked.sort(key=lambda hit: hit.ranking_score, reverse=True)

    return RecommendationResponse(
        query=question,
        collection=collection_name,
        matched_subject=matched.name if matched else None,
        mode="subject" if matched else "free_text",
        results=ranked[:limit],
    )
