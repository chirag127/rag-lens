# Vector Databases and Approximate Nearest Neighbor Search

A vector database stores high-dimensional embedding vectors and supports efficient similarity search. Unlike relational databases that query structured fields, vector databases retrieve semantically similar items based on distance metrics in embedding space.

## Embedding Representations

Neural models convert text, images, or other data into dense floating-point vectors (embeddings). Sentence-transformer models such as BGE-M3 produce 1024-dimensional embeddings optimized for semantic similarity. These models are trained with contrastive objectives so that semantically related sentences cluster near each other in vector space while unrelated sentences are far apart.

Popular embedding models:
- **BGE-M3**: multilingual, 1024 dims, strong on both dense and lexical signals
- **bge-small-en-v1.5**: 384 dims, fast on CPU, good for English-only use cases
- **all-MiniLM-L6-v2**: 384 dims, general-purpose sentence similarity
- **text-embedding-3-large**: OpenAI, 3072 dims, requires API key

## Approximate Nearest Neighbor (ANN) Algorithms

Exact nearest neighbor search is O(N×D) per query — infeasible for large collections. ANN algorithms trade a small accuracy loss for orders-of-magnitude speedup.

### HNSW (Hierarchical Navigable Small World)
HNSW builds a multi-layer graph where each layer is a sparser version of the layer below. Queries start at the top (coarse) layer and greedily navigate toward the query vector, then descend to finer layers. HNSW achieves recall > 0.99 at millisecond latency for millions of vectors. Parameters: M (connections per node), ef_construction (build-time beam width), ef_search (query-time beam width).

### IVF (Inverted File Index)
IVF partitions the vector space into Voronoi cells using k-means clustering. Each vector is assigned to its nearest centroid (cluster). At query time, only vectors in the nprobe nearest clusters are searched. IVF is memory-efficient but less accurate than HNSW for the same recall target.

### Product Quantization (PQ)
PQ compresses vectors by splitting them into M subvectors and quantizing each with a learned codebook of 256 codes. Compressed vectors occupy M bytes vs D×4 bytes for float32. Distance approximation errors reduce recall but enable billion-scale search on commodity hardware. IVFPQ combines IVF coarse quantization with PQ compression.

## LanceDB

LanceDB is an embedded vector database built on the Lance columnar format. Key properties:
- Zero server — runs in-process, data stored in a local directory
- Native hybrid search: vector (HNSW) + full-text (tantivy/BM25) in one query
- Reciprocal Rank Fusion (RRF) combines dense and sparse rankings natively
- Supports multi-modal data (text, images, embeddings)
- Python, JavaScript, and Rust APIs

Creating a table and searching in LanceDB:

```python
import lancedb
db = lancedb.connect(".lancedb")
table = db.create_table("docs", data=[{"text": "hello", "vector": [0.1, 0.2]}])
results = table.search([0.1, 0.2]).limit(5).to_list()
```

Hybrid search combines vector and full-text queries with RRF fusion, reducing the need to choose between semantic and keyword matching.

## Reciprocal Rank Fusion

RRF merges multiple ranked lists into a single ranking without requiring score calibration. The RRF score for a document d is:

RRF(d) = Σ_r 1 / (k + rank_r(d))

where rank_r(d) is d's rank in list r and k (typically 60) prevents very high-ranked items in one list from completely dominating. RRF consistently outperforms score-based combination in retrieval benchmarks and is robust to score scale differences between BM25 and dense retrievers.
