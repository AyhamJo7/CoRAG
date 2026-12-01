<div align="center">

<img src=".github/assets/banner.png" alt="CoRAG" width="800" />

# CoRAG

**Multi-hop question answering that keeps retrieving until it has the evidence.**

An LLM controller decomposes a question, finds what is still missing, retrieves again, and
answers with inline citations to the passages it used.

[![CI](https://github.com/AyhamJo7/CoRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/AyhamJo7/CoRAG/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20|%203.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Typed: mypy](https://img.shields.io/badge/typed-mypy-2a6db2.svg)](mypy.ini)

[Why](#why-corag) · [How it works](#how-it-works) · [Quickstart](#quickstart) · [HTTP API](#http-api) · [Evaluation](#evaluation) · [Layout](#repository-layout) · [Limitations](#limitations)

</div>

---

## Why CoRAG

Single-shot RAG embeds the question once and hopes the top-k passages contain everything.
That fails on **multi-hop** questions, where the second thing you need to look up depends on
the first answer:

> *Who was the first person to walk on the moon, and when did they return to Earth?*

CoRAG treats retrieval as a loop with a stopping rule instead of a single call:

| | Single-shot RAG | CoRAG |
| --- | --- | --- |
| Queries per question | 1 | Sub-queries from decomposition, plus gap-filling follow-ups |
| Knows what is missing | No | Gap analysis lists answered aspects, gaps and contradictions |
| Decides when to stop | Never (always k passages) | Self-critique returns *sufficient / not sufficient* |
| Repeats itself | n/a | Near-duplicate queries are skipped (cosine similarity > 0.85) |
| Answer provenance | Optional | Inline `[1]`, `[2]` citations mapped to source passages |

## How it works

```mermaid
flowchart TD
    Q([Question]) --> D["Decompose<br/>into sub-queries"]
    D --> S["Run each sub-query<br/>(skip near-duplicates)"]
    S --> C{"Self-critique:<br/>enough evidence?"}
    C -- yes --> G
    C -- "no" --> A["Gap analysis<br/>→ follow-up query"]
    A --> U{"New query and<br/>steps left?"}
    U -- yes --> R["Retrieve from FAISS"] --> C
    U -- no --> G
    G["Synthesise answer<br/>with inline citations"] --> Ans([Answer + citations])
```

The loop lives in [`retrieval/pipeline.py`](src/corag/retrieval/pipeline.py):

1. **Decompose** the question into sub-queries (one LLM call returning JSON; on a parse
   failure it falls back to the original question).
2. **Retrieve** for each sub-query from a FAISS index, up to `--max-steps`, skipping any query
   whose embedding is within cosine similarity 0.85 of one already run.
3. **Self-critique** the unique evidence gathered so far. If it is sufficient, stop.
4. Otherwise run **gap analysis**, which records answered aspects, gaps and contradictions,
   and take the first follow-up query. Stop if there is none, if it duplicates an earlier
   query, or when `--max-steps` is reached.
5. **Synthesise** ([`generation/synthesizer.py`](src/corag/generation/synthesizer.py)) an
   answer from the unique chunks. The model cites sources with `[n]` markers, and the
   synthesiser returns the matching citation list (id, title, URL) and can check that every
   marker in the answer maps to a real source.

Every LLM stage degrades safely: malformed JSON from the controller is logged and handled
(fall back to the original question, treat as *not sufficient*, or return no follow-ups)
instead of crashing the run.

## Quickstart

Requires Python 3.10+ and an OpenAI-compatible API key.

```bash
git clone https://github.com/AyhamJo7/CoRAG.git
cd CoRAG
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env        # then set OPENAI_API_KEY
```

**1. Build an index** from a JSONL corpus, one document per line:

```json
{"id": "1", "title": "Paris", "text": "Paris is the capital of France..."}
{"id": "2", "title": "France", "text": "France is a country in Europe..."}
```

```bash
corag-build-index data/corpus.jsonl data/index \
  --index-type Flat --chunk-size 512 --chunk-overlap 64
```

**2. Search**: run the multi-step loop and save the full trace (queries, chunks, scores, gaps):

```bash
corag-search \
  --question "Who was the first person to walk on the moon and when did they return to Earth?" \
  --index-dir data/index --max-steps 6 --k 8 --output trace.json
```

**3. Answer** from that trace, with citations, as Markdown:

```bash
corag-answer --trace trace.json --output answer.md
```

Steps 2 and 3 are scripted in [`examples/01_complex_query.sh`](examples/01_complex_query.sh),
which expects the index from step 1 at `data/index`.

## Command-line tools

| Command | Purpose |
| --- | --- |
| `corag-ingest` | Parse JSONL documents (file or directory) into the corpus format |
| `corag-build-index` | Chunk, embed and persist a FAISS index (`Flat` or `IVF`, `--nlist` for IVF) |
| `corag-search` | Run the multi-step retrieval loop and write a trace |
| `corag-answer` | Generate a cited answer from a trace |
| `corag-eval` | Benchmark on HotpotQA or 2WikiMultihopQA |
| `corag-serve` | Serve the whole pipeline over HTTP |

Every tool takes `--help`. Embeddings default to
`sentence-transformers/msmarco-distilbert-base-v4`; pass `--embedding-model` to use any other
sentence-transformers model. Defaults for the LLM, `k`, step budget and chunking can also be
set through `.env` ([`.env.example`](.env.example)).

## HTTP API

```bash
corag-serve --index-dir data/index --port 8000
```

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the capital of France?", "max_steps": 4, "k": 8}'
```

| Endpoint | Description |
| --- | --- |
| `POST /ask` | Run the full pipeline. Body: `question` (1 to 2000 chars), `max_steps` (1 to 10, default 6), `k` (1 to 50, default 8), `temperature` (0 to 2, default 0.2). Returns `answer`, `citations`, `num_steps`, `num_chunks`. |
| `GET /healthz` | `200` once the index and models are loaded, `503` before |
| `GET /version` | Service version and LLM model name |

Request bounds are validated, and internal errors return a generic `500` message while the
detail goes to the server log. **The service has no authentication and binds `0.0.0.0` by
default**: run it behind a gateway, or pass `--host 127.0.0.1`.

## Evaluation

```bash
corag-eval --dataset hotpotqa --split validation --index-dir data/index \
  --max-steps 6 --k 8 --max-examples 100 --output reports/hotpotqa_results
```

`--dataset` is `hotpotqa` or `2wikimultihopqa`. Results are written as a JSON summary plus a
detailed CSV. Metrics: **Exact Match** and **F1**, and, when the dataset provides gold
supporting documents, **retrieval precision/recall** (were the gold documents retrieved?) and
**citation precision/recall** (did the answer cite them?). See
[`docs/evaluation.md`](docs/evaluation.md).

**No benchmark numbers are published yet.** The old placeholder table was removed rather than
left reading "TBD"; results will be added with the exact command, model, index and commit that
produced them.

## Repository layout

```text
src/corag/
├── corpus/       document and chunk schemas, token-based chunker, JSONL ingestion
├── indexing/     sentence-transformers embedder, FAISS index (Flat / IVF) with persistence
├── controller/   LLM controller interface, OpenAI-compatible client, stage prompts
├── retrieval/    multi-step pipeline and retrieval state
├── generation/   citation-aware synthesis
├── evaluation/   dataset loaders, EM / F1 / retrieval metrics, evaluation harness
├── cli/          the six corag-* entry points
└── utils/        text helpers
configs/          reference defaults and prompts
docs/             architecture, evaluation, prompts, troubleshooting
tests/            unit tests driven by a scripted stub controller (no LLM calls)
```

## Development

```bash
make install    # pip install -e ".[dev]"
make lint       # ruff check
make format     # ruff format
make typecheck  # mypy
make test       # pytest
make all        # lint, typecheck and test
```

CI runs `ruff check`, `ruff format --check`, `mypy src/` and `pytest` with coverage on Python
3.10 and 3.11 for every push and pull request. See [CONTRIBUTING.md](CONTRIBUTING.md) and
[SECURITY.md](SECURITY.md).

## Limitations

- **Corpus-bound.** Answers are only as good as the indexed corpus; the system does not browse.
- **Cost and latency.** Each question makes several LLM calls (decompose, critique, gap
  analysis, synthesise) on top of the retrievals.
- **Controller quality matters.** Stopping depends on the LLM's JSON judgments; a weak model
  stops too early or loops on near-duplicates.
- **English-first.** Prompts and default embeddings target English text.
- **One LLM provider type.** Only OpenAI-compatible endpoints are supported today.

## Citation

```bibtex
@software{corag,
  author = {AyhamJo7},
  title  = {CoRAG: Adaptive Multi-Step Retrieval for Complex Queries},
  url    = {https://github.com/AyhamJo7/CoRAG}
}
```

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

[FAISS](https://github.com/facebookresearch/faiss) ·
[Sentence Transformers](https://www.sbert.net) ·
[HotpotQA](https://hotpotqa.github.io) ·
[2WikiMultihopQA](https://github.com/Alab-NII/2wikimultihop)
