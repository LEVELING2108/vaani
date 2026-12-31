# Vaani

A voice assistant that answers questions about Indian government schemes in Hindi, Marathi and English, and shows the source for every answer.

> Early development. Only the project setup is in place so far.

## Setup

Needs Python 3.12, Docker and Make.

```
make install
cp .env.example .env
make up
```

Qdrant's dashboard is then at http://localhost:6333/dashboard.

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

[MIT](LICENSE)
