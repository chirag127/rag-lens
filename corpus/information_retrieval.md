# Information Retrieval

Information retrieval (IR) is the process of obtaining relevant information from a collection of resources in response to a query. Modern IR systems span from web search engines to library catalogs and personal document search.

## Types of Retrieval Models

### Boolean Retrieval
The simplest retrieval model uses Boolean logic. Documents either match a query or they do not. A query like "database AND indexing" returns only documents containing both terms. While precise, Boolean retrieval gives no ranking and is unforgiving of synonyms.

### Vector Space Model
The vector space model (VSM) represents documents and queries as vectors in a high-dimensional term space. Each dimension corresponds to a unique term. The TF-IDF weighting scheme assigns higher weights to terms that appear frequently in a document but rarely in the corpus. Cosine similarity measures the angle between document and query vectors, enabling ranked retrieval.

TF-IDF = TF(t, d) × IDF(t)
where TF is term frequency and IDF = log(N / df(t)) with N = corpus size and df = document frequency.

### Probabilistic Retrieval
Probabilistic models estimate the probability that a document is relevant to a query. The BM25 algorithm (Best Match 25) is the dominant probabilistic model. It extends TF-IDF with document length normalization and a saturation function that prevents very frequent terms from dominating scores.

BM25 score(D, Q) = Σ IDF(qi) × (f(qi, D) × (k1 + 1)) / (f(qi, D) + k1 × (1 − b + b × |D| / avgdl))

Parameters k1 (term saturation, typically 1.2–2.0) and b (length normalization, typically 0.75) control behavior.

## Inverted Index

The inverted index is the data structure underlying most IR systems. It maps terms to the list of documents (postings) containing each term. A full inverted index stores:
- Term dictionary: sorted vocabulary
- Postings lists: document IDs with optional term frequency and position data
- Skip pointers: for efficient intersection of postings lists

Building an inverted index involves tokenization, stemming or lemmatization, stopword removal, and sorting by term. Large indexes are built using map-reduce or merge-sort external algorithms.

## Evaluation Metrics

IR systems are evaluated on a set of queries with known-relevant documents (a gold standard or qrels file).

**Precision**: fraction of retrieved documents that are relevant.
Precision@k (P@k) measures precision at rank k.

**Recall**: fraction of relevant documents that are retrieved.
Recall@k measures how many of the total relevant documents appear in the top k results.

**Mean Reciprocal Rank (MRR)**: average of reciprocal ranks of the first relevant result across queries. MRR = (1/|Q|) Σ 1/rank_i.

**Normalized Discounted Cumulative Gain (nDCG)**: measures ranking quality by discounting gains at lower ranks. DCG@k = Σ (2^rel_i − 1) / log2(i + 1). nDCG normalizes by the ideal DCG.

**Average Precision (AP)**: area under the precision-recall curve. Mean Average Precision (MAP) averages AP over all queries.
