# Generic Semantic Recommendation

Motor generico para buscar y recomendar elementos por similitud semantica a partir de cualquier JSON o JSONL.

El dominio lo define el archivo cargado: puede contener productos, documentos, libros, noticias, perfiles, tickets, contenidos u otra clase de elementos. La API convierte cada registro en embeddings locales, los guarda en Qdrant y devuelve un ranking con una justificacion simple.

## Flujo

```text
JSON / JSONL
  -> mapping o autodeteccion de registros
  -> embedding denso local (FastEmbed)
  -> embedding sparse BM25
  -> Qdrant
  -> busqueda hibrida + RRF
  -> ranking y justificacion
```

## Tecnologias

- Python 3.12+
- FastAPI
- Qdrant
- FastEmbed
- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- BM25 sparse embeddings

No se usan OpenAI, Mistral ni APIs pagas.

## Inicio rapido

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
docker compose up -d
.\.venv\Scripts\python.exe -m uvicorn recommendation_api.main:app --host 127.0.0.1 --port 8001
```

Swagger queda disponible en `http://127.0.0.1:8001/docs`.

## Formatos admitidos

Sin configuracion adicional, la carga admite:

- un array JSON en la raiz;
- JSONL, con un objeto por linea;
- un objeto con un unico array de registros;
- un unico objeto, tratado como un documento.

Cuando la estructura es anidada o se necesita controlar que texto se vectoriza, se envia un `mapping`:

```json
{
  "items_path": "catalog.items",
  "id_field": "sku",
  "title_field": "name",
  "content_fields": ["description", "category", "tags"],
  "metadata_fields": ["sku", "category"]
}
```

- `items_path`: ruta al array de registros, usando puntos.
- `id_field`: identificador estable del registro.
- `title_field`: nombre mostrado y usado para reconocer consultas por elemento.
- `content_fields`: campos incluidos en los embeddings.
- `metadata_fields`: campos guardados, pero no vectorizados.

Las rutas pueden ser anidadas, por ejemplo `payload.summary` o `attributes.tags`.

## Cargar un JSON

El repositorio incluye un dataset y su mapping en `examples/`:

```powershell
curl.exe -X POST http://127.0.0.1:8001/data/load-json `
  -F "file=@examples/sample_catalog.json;type=application/json" `
  -F "collection=sample_catalog" `
  -F "source=sample_catalog" `
  -F "mapping=<examples/sample_mapping.json"
```

Si el archivo tiene una forma simple, `mapping` se puede omitir.

## Consultar

`POST /data/recommend` reconoce dos modos:

```json
{
  "question": "quiero audio portatil para viajar",
  "collection": "sample_catalog",
  "limit": 3
}
```

También se puede mencionar un elemento ya cargado:

```json
{
  "question": "quiero algo similar a Aurora Headphones",
  "collection": "sample_catalog",
  "limit": 3
}
```

En ese caso usa el contenido del elemento como contexto, lo excluye del resultado y busca alternativas similares.

## Endpoints

| Metodo | Ruta | Uso |
|---|---|---|
| `GET` | `/health` | Estado de API y Qdrant |
| `GET` | `/collections` | Listar colecciones |
| `DELETE` | `/collections/{name}` | Eliminar una coleccion |
| `POST` | `/data/load-json` | Cargar JSON o JSONL |
| `POST` | `/data/search` | Busqueda hibrida directa |
| `POST` | `/data/recommend` | Ranking con justificaciones |

## Respuesta

Cada resultado tiene una forma independiente del JSON original:

```json
{
  "id": "...",
  "title": "Quiet Buds",
  "content": "...",
  "source": "sample_catalog",
  "metadata": {"sku": "audio-002", "category": "audio"},
  "score": 0.5,
  "ranking_score": 0.53,
  "justification": "Relacionado con la consulta por terminos presentes en el contenido: audio, travel."
}
```

## Costos y limites

La carga y las consultas se ejecutan localmente. No hay costo por token ni por request. La primera ejecucion descarga los modelos; luego se reutilizan desde cache. En un despliegue remoto solo existen los costos de infraestructura y almacenamiento.

La justificacion es heuristica, el score sirve para ordenar y no representa un porcentaje absoluto. La calidad depende principalmente de los campos elegidos en `content_fields` y de la calidad del texto cargado.
