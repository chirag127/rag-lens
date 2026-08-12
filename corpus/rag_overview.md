# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation (RAG) is a technique that enhances language model responses by retrieving relevant documents from an external knowledge base and conditioning the generation on those retrieved passages. RAG addresses the knowledge cutoff limitation of static LLMs and reduces hallucination by grounding answers in retrieved evidence.

## RAG Pipeline Components

A complete RAG system has two main phases: offline indexing and online query serving.

### Offline Indexing
1. **Document ingestion**: load source documents (PDF, Markdown, HTML, DOCX, etc.)
2. **Text extraction**: parse raw content, handling tables, headers, footnotes
3. **Chunking**: split documents into embed-sized segments (typically 200–600 tokens) with overlap to preserve context across chunk boundaries
4. **Embedding**: convert each chunk to a dense vector using a sentence-transformer model
5. **Indexing**: store vectors in a vector database with an ANN index; optionally build a full-text (BM25) index on the same chunks
6. **Metadata storage**: preserve source path, page number, chunk ID alongside each vector for citation

### Online Query Serving
1. **Query embedding**: embed the user query with the same model used during indexing
2. **Retrieval**: search the vector index for top-k candidates; optionally combine with BM25 hits and fuse via RRF
3. **Reranking**: score each candidate with a cross-encoder reranker; return top-n
4. **Answer generation**: concatenate retrieved passages as context and prompt a language model to synthesize an answer with citations

## Chunking Strategies

**Fixed-size windows**: split every N words with W words of overlap. Simple, predictable chunk size, but may cut mid-sentence.

**Sentence-aware splitting**: split at sentence boundaries; merge short sentences to meet a minimum length. Preserves grammatical units.

**Semantic chunking**: embed each sentence; start a new chunk when embedding similarity between consecutive sentences drops below a threshold. Keeps topically coherent content together at the cost of embedding all sentences at index time.

**Hierarchical chunking**: index both parent paragraphs and child sentences; retrieve child sentences for precise match, expand to parent for context before generation.

## Hybrid Retrieval

Pure dense retrieval misses exact keyword matches (names, codes, identifiers). Pure BM25 misses paraphrases and synonyms. Hybrid retrieval combines both:

1. Run dense retrieval → ranked list A
2. Run BM25 retrieval → ranked list B
3. Fuse with RRF → reranked list C
4. Cross-encoder rerank top-40 of C → final top-5

Studies show hybrid + rerank outperforms either component alone by 5–15 nDCG points on standard benchmarks (BEIR, MTEB). The cross-encoder reads the full query+document pair and produces a calibrated relevance score, correcting ANN and BM25 ranking errors.

## Cross-Encoder Reranking

A cross-encoder takes a (query, document) pair as a single input and outputs a scalar relevance score. Unlike bi-encoder models that embed query and document independently, cross-encoders attend across both — capturing exact phrase match and semantic alignment simultaneously.

Common cross-encoder models:
- **bge-reranker-v2-m3**: multilingual, strong on both English and multilingual tasks
- **cross-encoder/ms-marco-MiniLM-L-6-v2**: fast, English, trained on MS MARCO passage ranking
- **mixedbread-ai/mxbai-rerank-base-v1**: strong zero-shot reranking

Reranking is applied only to a small candidate set (20–50 documents) to keep latency bounded, since cross-encoder inference is O(candidates × sequence_length²) due to full attention.

## Answer Generation

The RAG prompt injects retrieved passages as context:

```
System: Answer using only the provided context. Cite sources as [doc_id].
Context:
[1] source: information_retrieval.md, page 1
BM25 score(D, Q) = ...

[2] source: vector_databases.md
HNSW builds a multi-layer graph ...

Question: What is BM25 and how does it compare to HNSW?
```

The language model synthesizes a grounded answer citing [1] and [2]. If no retrieved passage supports the question, a well-prompted RAG model should state that rather than hallucinate.

## Evaluation

RAG systems are evaluated on:
- **Retrieval quality**: Recall@k, MRR, nDCG@k — does the retriever find the relevant chunks?
- **Answer quality**: faithfulness (is the answer grounded in retrieved passages?), answer correctness, answer relevance
- **Latency**: p50 and p99 end-to-end latency for retrieval + generation

Retrieval quality is most controllable and is the primary lever for improving RAG systems. A retriever with Recall@5 = 0.9 gives the generator a 90% chance of having the relevant passage in context; even a perfect generator cannot fix a missed retrieval.
