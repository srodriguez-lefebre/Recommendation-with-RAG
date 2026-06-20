from recommendation_api.service import documents_from_json, find_subject, normalize


def sample_data() -> dict:
    return {
        "carrera": "Ingenieria en Computacion",
        "tipo_documento": "Objetivos curriculares",
        "materias": [
            {
                "unidad_curricular": "FUNDAMENTOS DE BASES DE DATOS",
                "objetivo_curricular": ["Modelado relacional, SQL y transacciones."],
            },
            {
                "unidad_curricular": "APRENDIZAJE AUTOMATICO",
                "objetivo_curricular": ["Modelos predictivos y aprendizaje a partir de datos."],
            },
        ],
    }


def test_curriculum_json_becomes_one_document_per_subject() -> None:
    documents = documents_from_json(sample_data(), "test")

    assert len(documents) == 2
    assert documents[0].name == "FUNDAMENTOS DE BASES DE DATOS"
    assert "SQL" in documents[0].content


def test_subject_is_detected_inside_natural_language_query() -> None:
    documents = documents_from_json(sample_data(), "test")

    match = find_subject("Me gusto Bases de Datos", documents)

    assert match is not None
    assert match.name == "FUNDAMENTOS DE BASES DE DATOS"


def test_normalize_removes_accents_and_case() -> None:
    assert normalize("Programacion y Lógica") == "programacion y logica"
