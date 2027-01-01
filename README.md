# Vaani

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?style=for-the-badge&logo=qdrant&logoColor=white)
![BGE-M3](https://img.shields.io/badge/BGE--M3-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white)
![Qwen](https://img.shields.io/badge/Qwen-615CED?style=for-the-badge&logo=qwen&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-261230?style=for-the-badge&logo=ruff&logoColor=D7FF64)

A voice assistant that answers questions about Indian government schemes in Hindi, Marathi and English, and shows the source for every answer.

> Early development. So far it can collect scheme documents, read them, and answer typed questions with sources. There is no voice or web app yet.

## Tech stack

| Part | Tools |
| --- | --- |
| Language | Python 3.12 |
| API | FastAPI, Uvicorn, Pydantic, server-sent events for streaming |
| Answers | Qwen 3.8 27B on Groq, called with the OpenAI Python client |
| Embeddings | BGE-M3 (int8), run on the CPU with ONNX Runtime |
| Search | Qdrant, combining vector search and BM25 keyword search with reciprocal rank fusion |
| PDF reading | PyMuPDF, Tesseract OCR for Hindi and Marathi |
| Press releases | httpx, Beautiful Soup |
| Local services | Docker Compose |
| Code quality | pytest, mypy, Ruff, pre-commit, gitleaks |

## Setup

Needs Python 3.12, Docker and Make.

```
make install
cp .env.example .env
make up
```

Qdrant's dashboard is then at http://localhost:6333/dashboard.

## Collect documents

```
.venv/bin/python -m ingestion.pib 2010304 2147017
```

On Windows, use `.venv/Scripts/python.exe`. The numbers are the `PRID` in a PIB release link. For each one, the command also finds the Hindi, Marathi and English versions, and saves clean text with its source link and date in `data/processed/pib/`.

It waits two seconds before each request, never downloads the same page twice, and stops if the site refuses access. PIB allows its material to be reproduced free of charge if the source is credited, see its [copyright policy](https://pib.gov.in/Content/102_2_Copyright-Policy.aspx).

## Read PDFs

Put the files in `data/raw/pdf/`, then:

```
docker compose -f infra/docker-compose.yml run --rm ingestion \
    python -m ingestion.pdf data/raw/pdf/file.pdf --language mr
```

The text inside Hindi and Marathi PDFs is often wrong even when the page looks right, so words are read with OCR (Tesseract). OCR makes mistakes with numbers, so each number is compared with the one stored in the PDF. Numbers that cannot be settled are listed under `needs_review` for that page in `data/processed/pdf/`.

## Search

List the documents to index in `ingestion/documents.toml`, then:

```
make up
.venv/bin/python -m ingestion.index
.venv/bin/python -m backend.rag_service.retrieval "How much does PM-KISAN pay?"
```

Questions and documents can be in different languages. The first run downloads the BGE-M3 embedding model (0.57 GB, int8) and embeds every chunk on the CPU. Later runs only embed what changed.

## Ask a question

Put a [Groq API key](https://console.groq.com/keys) in `.env` as `GROQ_API_KEY`, then start the service:

```
.venv/bin/python -m uvicorn backend.rag_service.api:app --port 8001
```

```
curl -N http://localhost:8001/answer -H "Content-Type: application/json" \
    -d '{"question": "How much does PM-KISAN pay?"}'
```

The answer is streamed as server-sent events:

| Event | Contents |
| --- | --- |
| `token` | The next piece of text, with citations such as `[1]` |
| `sources` | Title, link, pages and text of each cited passage |
| `done` | Language, whether an answer was found, and any numbers in the answer that are in none of the passages |
| `error` | `busy` when the request limit is used up, otherwise `unavailable` |

The answer is in the language of the question unless `language` is set to `en`, `hi` or `mr`. If the documents do not hold the answer, it says so. `POST /retrieve` returns only the matching passages.

The question and the passages are sent to Groq. Any OpenAI-compatible API works instead: set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_REASONING_EFFORT`.

## Layout

| Folder | Contents |
| --- | --- |
| `backend/` | Gateway, speech, RAG and text-to-speech services |
| `ingestion/` | Turns scheme documents into searchable chunks |
| `ml/` | Training scripts and notebooks |
| `eval/` | Evaluation dataset and metrics |
| `frontend/` | Web app |
| `infra/` | Docker Compose and deployment config |

## Commands

| Command | What it does |
| --- | --- |
| `make install` | Create the virtual environment and git hooks |
| `make lint` | Check style, formatting and types |
| `make test` | Run the tests |
| `make format` | Fix style and formatting |
| `make up` / `make down` | Start or stop local services |

## License

[MIT](LICENSE). Reading PDFs uses PyMuPDF, which has its own licence (AGPL-3.0 or commercial).
