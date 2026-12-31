# Vaani

A voice assistant that answers questions about Indian government schemes in Hindi, Marathi and English, and shows the source for every answer.

> Early development. So far it can collect scheme information from the Press Information Bureau (PIB).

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
