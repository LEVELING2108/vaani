# Questions about Indian government schemes

261 questions: 87 facts, each asked in English, Hindi and Marathi. 72 facts have an answer in the indexed documents and 15 do not.

| Type | Facts | What it tests |
| --- | --- | --- |
| `fact` | 34 | One amount, date, place or rule |
| `yes_no` | 28 | Someone describes their own case and asks if a rule applies |
| `latest` | 7 | The answer has changed, so an older rule is wrong |
| `list` | 3 | Several things that all belong in the answer |
| `no_answer` | 15 | The documents do not say, so the assistant must not answer |

## Format

`questions.toml` has one block per fact: the three wordings, a short reference answer in each language, and the evidence.

Evidence is a quote from the document and not the number of a passage. Quotes stay valid when documents are split differently, so two ways of splitting can be compared on the same questions. All passages that answer a question count as right, in any language.

About a third of the facts are marked `dev`, for choosing settings. The rest are `test`, for the final numbers. All three wordings of a fact are in the same split, otherwise the test questions would already be known in another language.

## How it was made

1. Each fact was taken from a document in `ingestion/documents.toml` and phrased the way a person would ask.
2. The results of keyword, vector and hybrid search were pooled and searched for the key words of each answer. Passages that turned out to hold an answer were added, so that a search is not marked wrong for finding one.

## Limits

- This is a first draft. The answers and the Hindi and Marathi wording have not been reviewed by hand yet.
- The questions were written after reading the documents. Real users ask less clearly.
- Only 27 documents are covered, and the rules are as of October 2026.
- Spoken questions, spelling mistakes, and Hindi typed in Latin letters are not covered.

## Adding a question

Add a block to `questions.toml`, then run `make test` and `make eval`. Scoring stops with an error if a quote is not in the index.

Press releases are from the [Press Information Bureau](https://pib.gov.in), Government of India. Orders and guidelines are from the Government of Maharashtra.
