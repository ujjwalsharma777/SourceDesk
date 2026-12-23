# SourceDesk

A local multi-document retrieval-augmented generation (RAG) app for asking questions about documents and checking answers against numbered passages. Compare three retrieval strategies on the same question without a cloud API key.

![SourceDesk workspace](docs/workspace.png)

[Demo script and interview guide](docs/INTERVIEW.md)

## Run locally

Use Python 3.12 and a running Ollama installation. In PowerShell from this folder run

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
ollama pull all-minilm
ollama pull qwen3.5:4b
.\.venv\Scripts\python app.py
~~~

Open http://127.0.0.1:8765. If Ollama is stopped, start its desktop app or run ollama serve in another terminal. Model downloads require internet access. After setup, inference uses the local Ollama API.

## Two-minute demo

1. Ask “At what battery level should we head back?” Expand the retrieved passages and inspect Hardware.md and verify 25 percent against the answer.
   Follow up with "And how many packs does it carry?" Inspect the rewritten search question under the answer. Start a new chat for each comparison.
2. Ask “What is the backup venue for bad weather?” Compare Keyword and Semantic. Check where Lab C ranks.
3. Ask “Who is the company CEO?” The sample documents do not say. Check whether the model abstains.
4. Select multiple text-based PDFs, UTF-8 TXT or Markdown files together. Ask a question and check the cited page. Restore the sample library to repeat the demo.

![Answer with ranked evidence](docs/evidence.png)

## Architecture

- app.py serves a single-user interface on loopback. Each batch replaces the active library across all tabs. Refresh other tabs after switching libraries.
- rag.py separates pages and paragraphs, then splits long paragraphs into 90-word windows with 20 words of overlap. The embedding model may truncate long inputs.
- ChromaDB persists MiniLM embeddings in a collection keyed by document content, filenames and embedding model. Semantic search queries the nearest 50 passages by cosine distance. Keyword retrieval uses BM25 with k1 = 1.5 and b = 0.75. Hybrid adds reciprocal ranks 1/(10 + rank) from both positive-score lists.
- Qwen rewrites follow-ups into standalone questions using the last three turns.
- The top three passages and question go to Qwen 3.5 4B. The app checks that citation numbers exist. A valid number does not guarantee the cited passage supports the claim.
- index.html displays evidence, page numbers and retrieval scores. Higher scores rank better within each method. Scores are not probabilities.

## Evaluation

Run `.\.venv\Scripts\python evaluate.py` to reproduce the retrieval experiment and print two generation smoke checks. Each question has one target passage identified by a distinctive substring. A zero in the rank list means the target was absent from the first three results.

| Method | Hit@1 | Hit@3 |
| --- | ---: | ---: |
| BM25 | 8/12 | 8/12 |
| MiniLM | 11/12 | 12/12 |
| Hybrid | 8/12 | 12/12 |

All methods succeeded on the first eight questions. Four additional paraphrases exposed vocabulary mismatch. Fusion sometimes promoted weaker lexical matches above the correct semantic result, so Semantic is the default. This tiny hand-written benchmark measures retrieval on eight passages, not answer accuracy or performance on unseen documents. Model versions can change results.

## Limits

Use trusted documents locally. No OCR or authentication. Maximum 10 files, 20 MB total, 5 MB per file, 50 pages per PDF, 250 passages per file and 500 per batch. The server processes one request at a time. Answers may be wrong or influenced by text in a document. Citation checks only validate reference numbers.

ChromaDB retains indexed text and vectors in .data even after switching libraries. To erase the indexes, stop the app and remove the project .data directory. Chat history includes excerpts in browser local storage. Clear history per library in the sidebar or clear site data for the local origin. Keep personal documents outside the repository.
