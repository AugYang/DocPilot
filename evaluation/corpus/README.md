# Synthetic benchmark corpus

These five UTF-8 files are topic-level extracts of the simulated clothing-store
knowledge in src/rag/test_knowledge.txt. No new policy facts were added.

The benchmark is synthetic and must not be presented as production performance.
Each manifest document_id is the MD5 of the exact file content, matching
KnowledgeBaseService. Index every file once through the existing uploader before
running the real retrieval benchmark. This uses the configured embedding API and
may incur provider charges.

Do not use the old combined test_knowledge.txt as a substitute: it produces one
document containing every topic, which makes document-level ranking metrics
uninformative.
