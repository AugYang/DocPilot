# Retrieval Methods Explained

DocPilot keeps retrieval evaluation separate from answer generation. All methods
receive the same immutable corpus chunks and questions; no chat model participates.

## Dense retrieval

Dense retrieval embeds a query and compares it with Chroma vectors. It is useful
for semantic paraphrases, but requires the configured embedding provider and a
strictly pre-indexed benchmark Collection.

## BM25

BM25 is an offline lexical baseline. The tokenizer combines jieba segmentation
with exact preservation of SKUs, model numbers, numbers, and units. It is usually
strong for product codes and policy wording, but weaker when query and document
use unrelated vocabulary.

## Hybrid retrieval and RRF

Hybrid retrieval independently obtains dense and BM25 candidate lists. Reciprocal
Rank Fusion gives an item at rank `r` the contribution `1 / (rrf_k + r)` from each
list, sums contributions by stable Chunk ID, and sorts deterministically. Raw dense
and BM25 scores are never compared because their scales are incompatible.

Candidate K controls how deeply each source is searched; final Top-K controls the
returned ranking. Duplicate chunks in a source contribute only once. Reports keep
source ranks and the fused score for diagnosis.

## Metric rank semantics

Metrics first slice the original ranking to K slots. Only then are relevant IDs
deduplicated for coverage. Thus `A, A, B` with relevant document `B` has zero
Recall/Hit/RR at K=2 and RR=1/3 at K=3. This prevents duplicate chunks from moving
a later document forward. Document-level metrics deduplicate document IDs; chunk-
level metrics compare exact `document_id:chunk_index` values.

## Fair comparison

Freeze dataset version, corpus fingerprint, chunk settings, Top-K values, embedding
model, and Collection contents. Run BM25 offline first, then dense and hybrid only
after the benchmark Collection is indexed. Synthetic scores test the designed
cases; they do not estimate production answer quality.
