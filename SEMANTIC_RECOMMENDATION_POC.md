# Generic Semantic Recommendation POC

## Objetivo

Validar un mecanismo reutilizable de busqueda y recomendacion semantica sobre registros provenientes de JSON o JSONL, sin asumir un dominio determinado.

## Arquitectura

```text
JSON -> adaptador configurable -> FastEmbed + BM25 -> Qdrant -> RRF -> ranking
```

- El mapping selecciona registros, titulo, contenido vectorizable y metadata.
- El embedding denso representa significado y cercania tematica.
- BM25 conserva coincidencias relevantes de palabras.
- Qdrant combina ambos rankings mediante Reciprocal Rank Fusion.
- La API puede consultar por texto libre o por el titulo de un elemento existente.

## Ventajas

- Un mismo servicio funciona con distintos dominios sin modificar codigo.
- La ejecucion es local y no tiene costo por request.
- Separa contenido semantico de metadata operativa.
- Permite reemplazar el modelo o la base vectorial sin cambiar el contrato HTTP.

## Limitaciones

- Los campos elegidos para vectorizar determinan la calidad del resultado.
- Textos demasiado breves o ambiguos producen recomendaciones menos precisas.
- La justificacion es heuristica y no generada por un modelo de lenguaje.
- Los scores ordenan resultados, pero no son porcentajes absolutos.
- La evaluacion de calidad debe definirse para cada dataset y caso de uso.

## Conclusion

El enfoque es viable como componente generico de recuperacion para recomendaciones o para alimentar posteriormente un flujo RAG. Cada integracion debe aportar su mapping y un conjunto de consultas esperadas para evaluar relevancia.
