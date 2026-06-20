# Recommendation with RAG

POC de recomendacion semantica de materias a partir de objetivos curriculares.

El proyecto implementa la parte de recuperacion semantica que puede alimentar un sistema RAG, pero no usa un LLM ni genera respuestas. Convierte cada materia y cada consulta en embeddings locales, los guarda en Qdrant y devuelve un ranking con una justificacion simple.

## Flujo

```text
JSON de materias
  -> texto por materia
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

### 1. Crear el entorno

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

### 2. Levantar Qdrant

```powershell
docker compose up -d
```

### 3. Levantar la API

```powershell
.\.venv\Scripts\python.exe -m uvicorn recommendation_api.main:app --host 127.0.0.1 --port 8001
```

Swagger queda disponible en:

```text
http://127.0.0.1:8001/docs
```

## Cargar las materias

Desde Swagger, usar `POST /data/load-json`, o desde PowerShell:

```powershell
curl.exe -X POST http://127.0.0.1:8001/data/load-json `
  -F "file=@objetivos_curriculares_fing.json;type=application/json" `
  -F "collection=objetivos_curriculares_fing" `
  -F "source=objetivos_curriculares_fing"
```

## Recomendar materias

Endpoint principal:

```text
POST /data/recommend
```

Body:

```json
{
  "question": "me gusta la web",
  "collection": "objetivos_curriculares_fing",
  "limit": 5
}
```

Otros ejemplos:

```text
me gusto crear programas
sistemas distribuidos
me gusta inteligencia artificial
quiero algo relacionado con seguridad
materias parecidas a Aprendizaje Automatico
me gusto Bases de Datos
```

## Endpoints

| Metodo | Ruta | Uso |
|---|---|---|
| `GET` | `/health` | Estado de API y Qdrant |
| `GET` | `/collections` | Listar colecciones |
| `DELETE` | `/collections/{name}` | Eliminar una coleccion |
| `POST` | `/data/load-json` | Cargar JSON o JSONL |
| `POST` | `/data/search` | Busqueda hibrida directa |
| `POST` | `/data/recommend` | Ranking con justificaciones |

## Costos

La carga y las consultas se ejecutan localmente. No hay costo por token ni por request. En un despliegue remoto solo existirian los costos de infraestructura del servidor y almacenamiento.

## Documentacion de la POC

Ver [POC_5_RECOMENDACION_SEMANTICA.md](POC_5_RECOMENDACION_SEMANTICA.md).
