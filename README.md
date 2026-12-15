# citerag

Hybrid-search RAG with **verified citations** and an **evaluation regression gate**.

Most RAG demos stop at "retrieve, stuff into a prompt, print the answer". This project
focuses on the parts that make RAG trustworthy and maintainable:

- **Hybrid retrieval**: BM25 and dense vectors fused with reciprocal rank fusion (RRF).
- **Cited answers**: every claim must carry a `[n]` marker pointing at a retrieved passage.
- **Citation verification**: each claim is checked for a citation, a valid passage number, and lexical support from the cited text. Fabricated or mismatched citations are flagged.
- **Abstention**: off-topic questions are refused before the model is called.
- **Eval harness with a regression gate**: a golden set, retrieval ablations (BM25 vs dense vs hybrid), end-to-end metrics, and a CLI that exits non-zero when quality drops (wired into CI).
- **Cost and latency visibility**: per-stage timings and token usage on every response.
- **Offline-first testing**: a deterministic fake LLM means tests and evals need no API key or network.

## Architecture

```
question
   |
   v
+-----------+     +-----------------+     +------------------+
| BM25      |     | Hashing dense   |     |  (swap in a real |
| (lexical) |     | embeddings      |<----+   Embedder here)  |
+-----+-----+     +--------+--------+     +------------------+
      |  ranked lists      |
      +---------+----------+
                v
        Reciprocal Rank Fusion  --> top-k passages
                |
                v
   coverage check (abstain if clearly off-topic) --no--> "I don't know..."
                | yes
                v
     LLM (Anthropic API or FakeLLM)  -- prompt: numbered passages, cite as [n]
                |
                v
     Citation verifier: cited? valid number? supported by passage text?
                |
                v
   Answer { text, citations, verification, timings_ms, usage }
```

## Quickstart

```bash
git clone https://github.com/MJV-07/citerag.git && cd citerag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[api,dev]"
cp .env.example .env          # defaults to the offline fake LLM

pytest                         # unit tests
citerag eval                   # golden-set evaluation + regression gate
citerag ask "How many requests per minute does the Pro plan allow?"
```

To use a real model, set `CITERAG_LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` in `.env`
(never commit `.env`; it is git-ignored). Run the API with:

```bash
uvicorn citerag.api:create_app --factory --port 8000
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "Which encryption is used for data at rest?"}'
```

## Sample output

`citerag ask "How many requests per minute does the Pro plan allow?"` (offline fake LLM):

```
The Free plan allows 60 requests per minute [1]. The Pro plan allows 600 requests per minute, with a burst allowance of twice that rate for up to 10 seconds [1].
  [1] rate-limits: Every API key is subject to a per-minute request limit that depends on the plan. ...
```

`/ask` returns structured JSON: the answer, the cited passages, a per-claim verification
(`supported`, `score`, `issue`), retrieval `coverage`, `timings_ms`
(`retrieve_ms`, `generate_ms`, `verify_ms`, `total_ms`) and token `usage`.

## Evaluation

`citerag eval` runs 18 questions (15 answerable, 3 unanswerable) against an 11-document,
27-chunk sample corpus (a fictional product help center in `data/corpus/`). Output from this
repository at the time of writing, using the offline fake LLM:

```
Retrieval (answerable questions, document level)
mode      recall@k     MRR
hybrid       1.000   1.000
bm25         1.000   0.956
dense        1.000   1.000

End to end (hybrid)
abstain accuracy    0.833
answer contains     1.000
citation precision  0.833
citation support    1.000
```

`evals/thresholds.json` holds the minimum score for each metric. `citerag eval` exits with
status 1 if any metric falls below its threshold, and CI runs it on every push.

### What the numbers do and do not show

Reading these results honestly matters more than the headline figures:

- **The corpus is too small to separate retrieval modes.** Recall@3 is 1.0 for all three; only BM25's MRR is slightly lower. This is a plumbing and regression test, not evidence that hybrid beats single-mode retrieval. Proving that needs a larger public benchmark (see next steps).
- **The fake LLM tests the system around the model, not the model.** It quotes the best-matching sentences. `answer contains` and `citation support` therefore measure retrieval, citation parsing and verification, not generation quality. Run `citerag eval --llm anthropic` for real-model numbers.
- **Abstention is the weak spot, and the eval says so.** The 3 unanswerable questions (CEO, on-premise edition, price) are all answered instead of refused, because they share words with the corpus. Lexical coverage of answerable questions (0.25 to 1.0) overlaps with unanswerable ones (0.27 to 0.42), so no threshold separates them. The default (0.25) is therefore a lenient pre-filter for clearly off-topic queries, chosen from a threshold sweep on this small set rather than a held-out one. With a real LLM, its instruction to reply "I don't know" does the rest.
- **Citation support is not relevance.** The verifier confirms a claim is lexically supported by the passage it cites. It cannot tell that a supported sentence fails to answer the question, which is exactly what happens in the three unanswerable cases (support rate 1.0).

## Project layout

```
src/citerag/
  text.py        tokenization, sentence splitting
  chunking.py    sentence-aware chunks with overlap
  bm25.py        Okapi BM25 + IDF-weighted query coverage
  embeddings.py  Embedder protocol + deterministic hashing embedder
  index.py       HybridIndex (BM25 + dense + RRF)
  llm.py         LLMClient protocol, FakeLLM, AnthropicClient (stdlib HTTP, retries)
  generate.py    prompt construction
  verify.py      citation verification
  pipeline.py    retrieve -> abstain? -> generate -> verify
  evals.py       golden set, metrics, regression gate
  api.py         FastAPI service     schemas.py  pydantic models
  cli.py         ask / eval / serve  config.py   env-based settings
tests/           64 unit tests (retrieval, verification, LLM client, pipeline, evals, CLI)
evals/           golden.jsonl + thresholds.json
data/corpus/     sample documents
```

## Design decisions

- **No hard SDK dependency.** `AnthropicClient` uses the standard library over HTTPS with retry and backoff on 429/5xx and an injectable transport, so it is unit-tested without network access.
- **Protocols for the pluggable parts.** `Embedder` and `LLMClient` are small interfaces; swapping in a sentence-transformer or another provider does not touch the pipeline.
- **Passages are treated as untrusted data.** The system prompt tells the model never to follow instructions found inside passages. This reduces, but does not eliminate, prompt-injection risk.
- **Secrets only via environment.** `.env` is git-ignored; `.env.example` documents every variable.

## Testing status

`pytest` runs 64 tests. `tests/test_api.py` (HTTP layer) is skipped automatically when
`fastapi` and `httpx` are not installed. It was not executed in the environment this
project was authored in, so run `pip install -e ".[api,dev]" && pytest` and check that it passes. CI installs
the extras and runs it.

## Limitations and next steps

- Replace the hashing embedder with a real embedding model and add a cross-encoder reranker.
- Evaluate on a public benchmark (for example a BEIR subset) to measure the real benefit of hybrid retrieval.
- Add an LLM-as-judge or NLI entailment check so verification measures meaning, not word overlap; use a learned answerability signal for abstention.
- Add more adversarial cases: prompt injection inside documents, conflicting sources, multi-hop questions.
- Streaming responses, request-level tracing, and an index persistence layer for large corpora.
