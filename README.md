# Vaani

<p>
  <img src="https://img.shields.io/badge/Python-20262E?style=flat-square&amp;logo=python&amp;logoColor=4B9CD3" alt="Python" width="80">
  <img src="https://img.shields.io/badge/FastAPI-20262E?style=flat-square&amp;logo=fastapi&amp;logoColor=05C7A5" alt="FastAPI" width="83">
  <img src="https://img.shields.io/badge/Pydantic-20262E?style=flat-square&amp;logo=pydantic&amp;logoColor=F0468A" alt="Pydantic" width="90">
  <img src="https://img.shields.io/badge/Qdrant-20262E?style=flat-square&amp;logo=qdrant&amp;logoColor=F2456B" alt="Qdrant" width="80">
  <img src="https://img.shields.io/badge/BGE--M3-20262E?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD21E" alt="BGE-M3" width="88">
  <img src="https://img.shields.io/badge/ONNX_Runtime-20262E?style=flat-square&amp;logo=onnx&amp;logoColor=9DB8D9" alt="ONNX Runtime" width="133">
  <img src="https://img.shields.io/badge/Docker-20262E?style=flat-square&amp;logo=docker&amp;logoColor=2496ED" alt="Docker" width="80">
  <img src="https://img.shields.io/badge/pytest-20262E?style=flat-square&amp;logo=pytest&amp;logoColor=2FB5F0" alt="pytest" width="76">
  <img src="https://img.shields.io/badge/Ruff-20262E?style=flat-square&amp;logo=ruff&amp;logoColor=D7FF64" alt="Ruff" width="61">
</p>

A voice assistant that answers questions about Indian government schemes in Hindi, Marathi and English, and shows the source for every answer.

> Early development. So far it can collect scheme documents, read them, and answer typed questions with sources. There is no voice or web app yet.

## Tech stack

| Part | Tools |
| --- | --- |
| Language | Python 3.12 |
| API | FastAPI, Uvicorn, Pydantic, server-sent events for streaming |
| Answers | gpt-oss-120b on Groq, called with the OpenAI Python client |
| Embeddings | BGE-M3 (int8), run on the CPU with ONNX Runtime |
| Search | Qdrant, with several vectors per passage; BM25 keyword search is kept for comparison |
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

List the documents to index in `ingestion/documents.toml`. PDFs need a publication date there, press releases bring their own. `skip_pages` leaves out part of a PDF, such as drawn tables that OCR cannot read. Then:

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
| `sources` | Title, link, publication date, pages and text of each cited passage |
| `done` | Language, whether an answer was found, and any numbers in the answer that are in none of the passages |
| `error` | `busy` when the request limit is used up, otherwise `unavailable` |

The answer is in the language of the question unless `language` is set to `en`, `hi` or `mr`. If the documents do not hold the answer, it says so. When two passages disagree, the model is told to use the newer one. `POST /retrieve` returns only the matching passages.

The question and the passages are sent to Groq. Any OpenAI-compatible API works instead: set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_REASONING_EFFORT`.

## Evaluation

`eval/dataset/` has 261 questions: 87 facts, each asked in three languages, with the words in the documents that prove the answer. See its [description](eval/dataset/README.md).

```
make up
make eval
```

Results on the 144 answerable test questions, with 95% intervals:

| Search | Right passage first | Right passage in the top 5 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- |
| Keyword (BM25) | 0.30 [0.21, 0.40] | 0.47 [0.38, 0.56] | 0.37 | 0.29 |
| Vector (BGE-M3), used now | 0.62 [0.51, 0.72] | 0.88 [0.80, 0.94] | 0.73 | 0.67 |
| Hybrid of both | 0.48 [0.39, 0.57] | 0.73 [0.64, 0.81] | 0.59 | 0.52 |

Each passage is split into parts of about 120 tokens with a vector each, and its best part decides its score. Each part starts with the title of its document and the English name of the scheme, which helps questions in another language.

The first version had one vector per passage and used hybrid search. What changed on the same questions:

| Right passage in the top 5 | First version | Now |
| --- | --- | --- |
| All test questions | 0.71 | 0.88 |
| A document in the language of the question has the answer | 0.88 | 0.90 |
| Only a document in another language has the answer | 0.55 | 0.86 |

Keyword search is off by default because it cannot match a question to a document in another language. The cost is that an abbreviation or code, such as PFMS, can rank lower than it did.

`make eval` uses the smaller development split. For the test split, run `python -m eval.retrieval_eval --split test`, and add `--misses` to list what was not found.

### Written answers

`make eval-answers` asks the questions, and a second model (Qwen3.8 27B) compares each answer with the reference answer and the passages it cites. First results on the development questions, each asked in one language:

| Check | Passed | 95% interval |
| --- | --- | --- |
| Right answer | 22 of 24 | 0.79 to 1.00 |
| Declined, when the documents do not say | 5 of 5 | 0.48 to 1.00 |
| Cites a passage that holds the answer | 21 of 22 | 0.86 to 1.00 |
| In the language of the question | 29 of 29 | 0.88 to 1.00 |

Of the two that did not pass the first check, one answer was incomplete, and one question was declined because the search did not find the passage.

These numbers are early:

- They are from before the last change to the search, which added scheme names and skipped unreadable tables.
- There are few questions, and they are the ones used during development. The test questions have not been asked yet.
- The judge has not been compared with people.

The judge also lists each claim in an answer that the passages do not say. `python -m eval.judge_check` tries it on 34 made-up answers with a known verdict:

| Made-up answers | Right about unbacked claims | Verdict is right |
| --- | --- | --- |
| Right, plus one small claim that the passage does not say | 9 of 10 | 6 of 10 |
| Right, plus more that the passage does say | 8 of 8 | 8 of 8 |
| Others, mostly plain mistakes | 10 of 10 | 16 of 16 |

It is not complete on real answers. Of the 23 that made claims, two had a detail that the passages do not say, and it found one of them. An extra claim that contradicts the passage can also make it call a right answer partly right or wrong.

Groq's free plan allows about 50 answers a day. Replies are saved in `data/eval/`, so the same command goes on where it stopped. Add `--keep-going` to wait for the limits instead, and `--rounds 1` to ask each question in one language only.

### Question language

The answer is written in the language of the question, so Hindi and Marathi have to be told apart. Grammar words decide first, then letter groups that are typical of one language. Share of questions taken for the wrong language:

| Questions not used for training | Hindi | Marathi |
| --- | --- | --- |
| Everyday questions (1,265 Hindi, 7,657 Marathi) | 0.2% | 0.1% |
| Three-word pieces of scheme documents | 2.1% | 5.7% |

`python -m ml.question_language.train` learns the letter groups again and prints these numbers. The everyday questions come from [Tatoeba](https://tatoeba.org) (CC BY 2.0 FR). Hindi or Marathi typed in English letters is not recognised yet and is answered in English.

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
| `make eval` | Score the search on the evaluation questions |
| `make eval-answers` | Score the written answers, which uses the Groq limit |
| `make format` | Fix style and formatting |
| `make up` / `make down` | Start or stop local services |

## License

[MIT](LICENSE). Reading PDFs uses PyMuPDF, which has its own licence (AGPL-3.0 or commercial).
