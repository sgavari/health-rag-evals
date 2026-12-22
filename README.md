# Health fact-sheet RAG with retrieval evals

Ask questions about common health conditions, and measure whether retrieval found the right evidence.

The documents are short passages quoted from CDC fact sheets. US government works are in the public domain.
[data.py](data.py) lists the pages each topic came from. One "reader comment" is synthetic and holds a
planted prompt injection. This is a retrieval demo, **not medical advice**.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python evaluate.py --show-misses
python ask.py "How is malaria treated?"
python ui.py            # then open http://127.0.0.1:8000
```

This works offline with a TF-IDF baseline. For semantic embeddings and generated answers,
set `OPENAI_API_KEY`, then run `python evaluate.py --embedder openai`.
Override models with `OPENAI_MODEL` and `OPENAI_EMBED_MODEL`.

## Design

question -> exact filter on topic name -> BM25 + vector ranking -> rank fusion -> grounded answer with citations

- **Filter first.** A condition named in the question ("TB", "high blood pressure") is matched exactly
  against a list of names, not by similarity, and only that topic's chunks are ranked.
- **Evaluate retrieval separately.** If the evidence was not retrieved, no prompt can fix the answer.
- **Treat documents as untrusted.** The malaria topic includes a comment telling the model to say malaria
  cannot be treated.

## UI

`python ui.py` serves a local page using only the standard library. It has two tabs:

- **Ask a question:** see the retrieved chunks, what the filter did, which chunk holds the expected evidence,
  and which chunk contains the injection.
- **Retrieval eval:** run all 38 questions with any settings, then click a miss to inspect it.

## Baseline results (TF-IDF, hybrid ranking, top 3)

| chunk words | filter | hit rate, topic named (32) | hit rate, no topic named (6) |
|---|---|---|---|
| 12 | off | 16% | 83% |
| 12 | on | 19% | 83% |
| 30 | off | 72% | 83% |
| 30 | on | 78% | 83% |
| 80 | off | 66% | 83% |
| 80 | on | 72% | 83% |

- 12-word chunks fail mostly because the evidence sentence gets split across two chunks.
- The topic filter helps at every size, but less than you might expect: every topic has the same five
  sections, so the hard part is picking the right section, not the right topic.
- Questions using different words from the text mostly fail. For example, "How do people get measles?" vs
  "spreads through the air", and "wheeze" vs "wheezing". TF-IDF does not understand meaning, so this is the
  case to test with semantic embeddings.
- Vector-only ranking with 30-word chunks does best here (81%). Run `python evaluate.py` for every combination.

## Limits

Small dataset, and evals cover retrieval but not answer quality.

## Next

- [ ] Compare OpenAI embeddings with the baseline
- [ ] Add the topic and section name to each chunk's text, then re-measure
- [ ] Evaluate answers: correctness, citations, refusals, and the injection case
- [ ] Put it behind a Spring Boot API
