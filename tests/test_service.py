import pytest

from recommendation_api.models import JsonMapping
from recommendation_api.service import documents_from_json, find_item, normalize


def sample_data() -> dict:
    return {
        "catalog": {
            "items": [
                {
                    "sku": "audio-001",
                    "name": "Aurora Headphones",
                    "description": "Wireless audio with active noise cancellation.",
                    "category": "audio",
                },
                {
                    "sku": "office-001",
                    "name": "Focus Keyboard",
                    "description": "Mechanical keyboard for writing and programming.",
                    "category": "office",
                },
            ]
        }
    }


def mapping() -> JsonMapping:
    return JsonMapping(
        items_path="catalog.items",
        id_field="sku",
        title_field="name",
        content_fields=["description", "category"],
        metadata_fields=["sku", "category"],
    )


def test_mapping_converts_nested_json_to_documents() -> None:
    documents = documents_from_json(sample_data(), "test", mapping())

    assert len(documents) == 2
    assert documents[0].title == "Aurora Headphones"
    assert "noise cancellation" in documents[0].content
    assert documents[0].metadata == {"sku": "audio-001", "category": "audio"}


def test_item_is_detected_inside_natural_language_query() -> None:
    documents = documents_from_json(sample_data(), "test", mapping())

    match = find_item("Show me products similar to Aurora Headphones", documents)

    assert match is not None
    assert match.title == "Aurora Headphones"


def test_single_array_is_detected_without_mapping() -> None:
    documents = documents_from_json({"records": [{"name": "One"}, {"name": "Two"}]}, "test")

    assert [document.title for document in documents] == ["One", "Two"]


def test_ambiguous_arrays_require_items_path() -> None:
    with pytest.raises(ValueError, match="Multiple arrays"):
        documents_from_json({"first": [], "second": []}, "test")


def test_normalize_removes_accents_and_case() -> None:
    assert normalize("Recomendacion Semantica") == "recomendacion semantica"
