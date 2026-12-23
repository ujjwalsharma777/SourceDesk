# Interview guide

## A 30-second walkthrough

I built SourceDesk to let people ask follow-up questions about multiple documents locally. It extracts text with page metadata, embeds overlapping passages with MiniLM and stores them in ChromaDB. Qwen rewrites follow-ups before retrieval and generates answers with references to the retrieved passages. I compared three retrieval methods on the same questions and exposed the evidence so a user can inspect a questionable answer.

## Live demo

1. Ask "At what battery level should we head back?" Expand the sources and show Hardware.md.
2. Ask "And how many packs does it carry?" Expand the sources to show the standalone search question.
3. Start a new chat. Try "What is the backup venue for bad weather?" with keyword and semantic search in separate chats. Explain how vocabulary affects retrieval.
4. Ask "Who is the company CEO?" Show the response and explain why unrelated matches can still appear.

## Questions to prepare for

**Why RAG?** Updating a document requires indexing its passages. The generator weights stay unchanged. Retrieval also supplies text the reader can inspect.

**Why overlap?** The last 20 words of a 90-word window provide context at boundaries. More overlap increases index size and can crowd out distinct evidence.

**Why combine methods?** BM25 favors discriminative words and identifiers. Dense retrieval finds paraphrases. Reciprocal rank fusion adds 1/(10 + rank) for each positive result. Rank fusion avoids comparing raw scores across scales but can promote irrelevant word matches.

**How does memory work?** The browser stores chats by library. A rewrite call uses up to three prior exchanges to resolve references. Only the rewritten question and retrieved passages go into the answer call. An incorrect rewrite can change the answer.

**How do you evaluate it?** Hit@3 asks whether one of the first three passages contains a predefined target substring. The demo set is small and hand-written. For a stronger evaluation I would use held-out documents, human judgments of citation support, unanswerable questions and latency percentiles.

**What can fail?** Scanned PDFs need OCR. A citation number can be valid while its claim is unsupported. Documents may include misleading instructions. This single-user prototype has no access isolation.

## Resume bullet

Built a local multi-document RAG assistant using Python, ChromaDB, MiniLM and Qwen, with conversational query rewriting, page-level citations and a reproducible comparison of BM25, dense retrieval and reciprocal rank fusion.
