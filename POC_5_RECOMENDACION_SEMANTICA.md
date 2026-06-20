# POC 5 - Recomendacion semantica de materias similares

## Objetivo

Validar si una base vectorial puede recomendar materias relacionadas por contenido, intereses o similitud tematica.

## Datos

La POC incluye `objetivos_curriculares_fing.json`, con 42 materias. Cada materia se representa mediante su nombre y objetivos curriculares; carrera y tipo de documento quedan como metadata.

## Arquitectura

```text
JSON -> documentos por materia -> FastEmbed + BM25 -> Qdrant -> busqueda RRF -> ranking
```

- **Embedding denso:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensiones.
- **Embedding sparse:** `Qdrant/bm25`.
- **Base vectorial:** Qdrant local en Docker.
- **API:** FastAPI.

No se usan OpenAI, Mistral, OCR ni un LLM generativo.

## Comportamiento

`POST /data/recommend` admite dos modos:

1. Si reconoce una materia en la consulta, usa sus objetivos como contexto, excluye la materia original y recomienda otras.
2. Si no reconoce una materia, interpreta la consulta como un interes libre.

Cada resultado incluye el score de Qdrant, un score de ranking local y una justificacion por terminos compartidos o cercania semantica.

## Ejemplos observados

- `web` prioriza WIR.
- `sistemas distribuidos` prioriza Sistemas Operativos y Redes.
- `me gusto crear programas` prioriza materias de Programacion e Ingenieria de Software.
- `inteligencia artificial` recupera Aprendizaje Automatico y materias matematicas relacionadas.

## Ventajas

- Consulta por significado y no solo por coincidencia exacta.
- Ejecucion completamente local, sin costo por request.
- Combina semantica y palabras clave mediante RRF.
- La arquitectura permite cambiar el modelo o Qdrant sin modificar el contrato HTTP.

## Limitaciones

- El dataset solo contiene objetivos curriculares; temarios, areas y keywords mejorarian la calidad.
- El modelo tiene contexto corto para textos extensos.
- La justificacion es heuristica y no generada por un LLM.
- El score ordena resultados, pero no es un porcentaje absoluto de similitud.
- La evaluacion actual es cualitativa y sobre un conjunto pequeno.

## Conclusion

El enfoque es viable para el sistema final. Incluso con un conjunto reducido se obtienen recomendaciones tematicamente razonables. La siguiente iteracion deberia enriquecer los datos y definir una evaluacion con consultas y resultados esperados validados por estudiantes o docentes.
