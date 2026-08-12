# Natural Language Processing Fundamentals

Natural Language Processing (NLP) is a field at the intersection of computer science, artificial intelligence, and linguistics concerned with enabling computers to process and understand human language.

## Text Preprocessing

Raw text requires preprocessing before it can be used in machine learning models. Common steps:

**Tokenization** splits text into tokens — words, subwords, or characters. Word tokenization on whitespace and punctuation is simple but fails on languages without spaces (Chinese, Japanese). Subword tokenization (Byte-Pair Encoding, WordPiece, SentencePiece) handles morphologically rich languages and out-of-vocabulary words by splitting rare words into frequent subword units.

**Stopword removal** eliminates common function words (the, a, is, of) that carry little semantic content. Useful for IR systems but harmful for tasks where function words matter (e.g., "not good" vs "good" — negation requires keeping "not").

**Stemming** reduces words to their root form by removing suffixes: "running" → "run", "studies" → "studi". Porter stemmer and Snowball stemmer are common English stemmers. Stems are not always valid words.

**Lemmatization** maps words to their dictionary base form using morphological analysis: "better" → "good", "ran" → "run". More linguistically accurate than stemming but slower.

**Named Entity Recognition (NER)** identifies and classifies named entities: persons, organizations, locations, dates, monetary values. Enables downstream tasks like question answering, relation extraction, and knowledge graph construction.

## Language Models

A language model assigns probability to sequences of tokens: P(w1, w2, ..., wn). Traditional n-gram models estimate probabilities from counts with back-off smoothing. Neural language models use learned representations.

### Transformer Architecture

The Transformer (Vaswani et al., 2017) replaced recurrent architectures with self-attention. Key components:
- **Self-attention**: each token attends to all other tokens, weighted by query-key dot products
- **Multi-head attention**: multiple attention heads capture different relationship types
- **Position encoding**: adds positional information absent in the permutation-invariant attention
- **Feed-forward layers**: applied identically to each position after attention
- **Layer normalization** and **residual connections**: stabilize training

Complexity: O(n²d) in sequence length n and model dimension d. Efficient variants (Longformer, BigBird) reduce quadratic attention to linear for long sequences.

### BERT and Bidirectional Encoders

BERT (Bidirectional Encoder Representations from Transformers) pre-trains a transformer encoder on masked language modeling (MLM) and next sentence prediction. Masking 15% of tokens and predicting them forces the model to build rich contextual representations. Fine-tuned BERT variants dominate classification, NER, and reading comprehension benchmarks.

Sentence-BERT (SBERT) adds a pooling layer and contrastive fine-tuning with sentence pairs to make BERT produce semantically meaningful sentence embeddings suitable for cosine similarity comparison.

### Generative Models

GPT-family models (decoder-only transformers) predict the next token given all previous tokens. Trained on next-token prediction at scale, they acquire broad world knowledge and instruction-following capabilities. In-context learning (ICL) enables few-shot task adaptation by prepending examples to the prompt without gradient updates.

## Semantic Search vs Keyword Search

Traditional keyword search (BM25, TF-IDF) matches query terms against document terms. Advantages: exact match, no model needed, fast, interpretable.

Semantic search uses dense embeddings to match meaning rather than surface form. "What is the capital of France?" retrieves "Paris is the largest city in France" even if the query word "capital" doesn't appear. Advantages: handles paraphrase, synonymy, multilingual queries. Disadvantages: misses exact identifiers (product codes, error codes), requires a GPU or slow CPU inference.

**Hybrid retrieval** (dense + sparse) captures both advantages. Industry evaluations consistently show that hybrid retrieval outperforms either component alone on information retrieval benchmarks (BEIR, MS MARCO, MIRACL).
