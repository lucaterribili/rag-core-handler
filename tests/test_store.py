import pytest

pytest.importorskip("qdrant_client")

from rag_core_handler import KEYWORD_INDEXES
from rag_core_handler.store import Point, QdrantStore, create_client


@pytest.fixture()
def store():
    return QdrantStore(create_client(url=":memory:"))


def _pts(doc, n=2):
    return [Point(id=f"00000000-0000-0000-0000-0000000000{doc}{i}", vector=[1.0 if i == 0 else 0.0, 0.0 if i == 0 else 1.0, 0.0],
                  payload={"document_id": str(doc), "text": f"chunk {i}"}) for i in range(n)]


def test_ensure_collection_creates_and_is_idempotent(store):
    store.ensure_collection("rag_x", 3)
    store.ensure_collection("rag_x", 3)
    assert store.collection_exists("rag_x") and not store.collection_exists("altra")


def test_ensure_collection_refuses_other_dimensions(store):
    store.ensure_collection("rag_x", 3)
    with pytest.raises(ValueError, match="dimensioni"):
        store.ensure_collection("rag_x", 4)


def test_upsert_and_search_with_threshold_and_document_filter(store):
    store.ensure_collection("rag_x", 3, keyword_indexes=[])
    store.upsert("rag_x", _pts(1) + _pts(2))
    hits = store.search("rag_x", [1.0, 0.0, 0.0], limit=10)
    assert hits[0].payload["text"] == "chunk 0" and hits[0].score == pytest.approx(1.0)
    assert {h.payload["document_id"] for h in store.search("rag_x", [1.0, 0.0, 0.0], document_ids=["2"])} == {"2"}
    assert all(h.score >= 0.5 for h in store.search("rag_x", [1.0, 0.0, 0.0], score_threshold=0.5))


def test_delete_document_removes_only_its_chunks(store):
    store.ensure_collection("rag_x", 3, keyword_indexes=[])
    store.upsert("rag_x", _pts(1) + _pts(2))
    assert store.delete_document("rag_x", 1) is True
    assert {h.payload["document_id"] for h in store.search("rag_x", [1.0, 0.0, 0.0], limit=10)} == {"2"}


def test_delete_document_returns_false_instead_of_raising(store):
    assert store.delete_document("non_esiste", 1) is False


def test_search_with_metadata_filters(store):
    store.ensure_collection("rag_x", 3, keyword_indexes=["intent"])
    a, b = _pts(1)
    a.payload["intent"], b.payload["intent"] = "opening_hours", "contacts"
    store.upsert("rag_x", [a, b])
    hits = store.search("rag_x", [1.0, 0.0, 0.0], limit=10, filters={"intent": "contacts"})
    assert [h.payload["intent"] for h in hits] == ["contacts"]


def test_search_all_merges_collections_by_score_and_tags_the_source(store):
    store.ensure_collection("rag_a", 3, keyword_indexes=[])
    store.ensure_collection("rag_b", 3, keyword_indexes=[])
    store.ensure_collection("rag_altra_dimensione", 4, keyword_indexes=[])
    store.upsert("rag_a", [Point(id="00000000-0000-0000-0000-000000000001", vector=[1.0, 0.0, 0.0], payload={"text": "a"})])
    store.upsert("rag_b", [Point(id="00000000-0000-0000-0000-000000000002", vector=[0.9, 0.1, 0.0], payload={"text": "b"}),
                           Point(id="00000000-0000-0000-0000-000000000003", vector=[0.0, 1.0, 0.0], payload={"text": "c"})])
    hits = store.search_all([1.0, 0.0, 0.0], limit=2)
    assert [(h.collection, h.payload["text"]) for h in hits] == [("rag_a", "a"), ("rag_b", "b")]
    assert store.list_collections(vector_size=3) == ["rag_a", "rag_b"] and len(store.list_collections()) == 3
    assert {h.collection for h in store.search_all([1.0, 0.0, 0.0], collections=["rag_b"])} == {"rag_b"}
    assert all(h.score >= 0.5 for h in store.search_all([1.0, 0.0, 0.0], score_threshold=0.5))


def test_search_all_skips_a_collection_that_fails(store):
    store.ensure_collection("rag_a", 3, keyword_indexes=[])
    store.upsert("rag_a", _pts(1))
    assert [h.collection for h in store.search_all([1.0, 0.0, 0.0], collections=["manca", "rag_a"])][:1] == ["rag_a"]
