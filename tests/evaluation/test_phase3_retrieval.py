import json
from pathlib import Path

from langchain_core.documents import Document

from rag.config_data import PROJECT_ROOT
from rag.evaluation.dataset_validator import validate_dataset
from rag.evaluation.runner import load_dataset
from rag.retrieval.bm25_retriever import BM25Retriever, ChineseMixedTokenizer
from rag.retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion


def doc(chunk_id: str, text: str = "内容") -> Document:
    document_id, chunk_index = chunk_id.split(":")
    return Document(page_content=text, metadata={"chunk_id": chunk_id,
        "document_id": document_id, "chunk_index": int(chunk_index), "source": "test.txt"})


def test_mixed_tokenizer_preserves_sku_number_and_chinese() -> None:
    tokens = ChineseMixedTokenizer()("型号 AX1P-256-BLK 支持 65W 快充，售价 4299元")
    assert "ax1p-256-blk" in tokens
    assert "65w" in tokens
    assert "4299元" in tokens
    assert any(token in tokens for token in ("支持", "快充"))


def test_bm25_empty_and_exact_sku_retrieval() -> None:
    retriever = BM25Retriever([doc("a:0", "普通手机"), doc("b:0", "SKU AX1P-256-BLK Pro 手机")], top_k=1)
    assert retriever.invoke("") == []
    assert retriever.invoke("AX1P-256-BLK")[0].metadata["document_id"] == "b"


def test_bm25_ties_are_stable_by_chunk_id() -> None:
    results = BM25Retriever([doc("b:0"), doc("a:0")], top_k=2).invoke("不存在")
    assert [item.metadata["chunk_id"] for item in results] == ["a:0", "b:0"]


def test_rrf_deduplicates_chunks_and_keeps_source_ranks() -> None:
    fused = reciprocal_rank_fusion(
        [("dense", [doc("a:0"), doc("b:0")]), ("bm25", [doc("b:0"), doc("a:0"), doc("a:0")])],
        rrf_k=60, top_k=2,
    )
    assert {item.metadata["chunk_id"] for item in fused} == {"a:0", "b:0"}
    assert all(item.metadata["source_ranks"] for item in fused)


def test_rrf_tie_order_is_deterministic() -> None:
    fused = reciprocal_rank_fusion([("dense", [doc("b:0"), doc("a:0")]),
                                    ("bm25", [doc("a:0"), doc("b:0")])], top_k=2)
    assert [item.metadata["chunk_id"] for item in fused] == ["a:0", "b:0"]


def test_hybrid_candidate_limits_and_top_k() -> None:
    class Fake:
        def __init__(self, values): self.values = values
        def invoke(self, _query): return self.values
    hybrid = HybridRetriever(Fake([doc("a:0"), doc("x:0")]),
                              Fake([doc("b:0"), doc("y:0")]),
                              top_k=2, dense_candidate_k=1, bm25_candidate_k=1)
    assert {item.metadata["chunk_id"] for item in hybrid.invoke("q")} == {"a:0", "b:0"}


def test_enterprise_dataset_validator_and_shape() -> None:
    path = PROJECT_ROOT / "evaluation/datasets/enterprise_v2.json"
    report = validate_dataset(path)
    assert report["valid"] is True
    assert report["document_count"] == 30
    assert report["question_count"] == 60
    assert report["multi_chunk_document_count"] >= 5
    assert report["multi_document_question_count"] == 8


def test_validator_rejects_dangling_ground_truth(tmp_path: Path) -> None:
    source = PROJECT_ROOT / "evaluation/datasets/enterprise_v2.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["samples"][0]["relevant_document_ids"] = ["missing"]
    target = tmp_path / "invalid.json"
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    report = validate_dataset(target)
    assert report["valid"] is False
    assert "missing documents" in report["errors"][0]


def test_old_dataset_remains_compatible() -> None:
    dataset = load_dataset(PROJECT_ROOT / "evaluation/datasets/retrieval_eval.json")
    assert dataset.version == "unspecified"
    assert dataset.samples[0].query_type == "unspecified"
