import uuid

from rag_core_handler import RagChunk, SCHEMA_VERSION, build_payload, collection_name, payload_schema_version, point_id


def test_collection_name_prefers_domain_name_then_name_then_id():
    assert collection_name(domain_name="Comune Di Bologna!") == "rag_comune_di_bologna"
    assert collection_name(name="ASL 3") == "rag_asl_3"
    assert collection_name(domain_id="a1-b2") == "rag_a1_b2"
    assert collection_name(domain_name="!!!", domain_id="a1-b2") == "rag_a1_b2"


def test_point_id_is_the_historical_uuid5_formula():
    expected = str(uuid.uuid5(uuid.NAMESPACE_DNS, "dom_doc_3"))
    assert point_id("dom", "doc", 3) == expected
    assert point_id("dom", "doc", 3) != point_id("dom", "doc", 4)


def _chunk():
    return RagChunk(heading="Orari", text="Aperto.", part=0, index=2)


def test_payload_has_the_indexed_fields_and_schema_version():
    ents = [{"entity": "DATE", "value": "lunedì"}, {"entity": "CITY", "value": "Bologna"}]
    p = build_payload(chunk=_chunk(), total_chunks=5, document_id=7, domain_id=1, domain_name="asl", title="PS",
                      url=None, embedding_model="m", entities=ents, indexed_at="2026-01-01T00:00:00+00:00")
    assert p["schema_version"] == SCHEMA_VERSION
    assert (p["document_id"], p["domain_id"], p["chunk_index"], p["total_chunks"], p["url"]) == ("7", "1", 2, 5, "")
    assert p["entity_types"] == ["CITY", "DATE"]
    assert p["entity_values"] == ["Bologna", "lunedì"]     # senza `subject_entities` ripiega su tutte le entità


def test_entity_values_use_subject_entities_when_present():
    ents = [{"entity": "CITY", "value": "Bologna"}, {"entity": "CITY", "value": "Roma"}]
    subj = [{"entity": "CITY", "value": "Roma"}]
    p = build_payload(chunk=_chunk(), total_chunks=1, document_id=1, domain_id=1, domain_name="d", title="t",
                      url="u", embedding_model="m", entities=ents, subject_entities=subj)
    assert p["entity_values"] == ["Roma"]
    assert p["entity_types"] == ["CITY"]


def test_old_payload_without_schema_version_counts_as_version_0():
    assert payload_schema_version({"text": "x"}) == 0
    assert payload_schema_version({"schema_version": 2}) == 2
    assert payload_schema_version(None) == 0


def test_chunk_metadata_from_cognitor_and_extra_fields_enter_the_payload():
    c = RagChunk(heading="Orari", text="Aperto.", index=0, intent="opening_hours", intent_confidence=0.9,
                 entities=[{"entity": "DEPARTMENT", "value": "Radiologia"}], questions=[{"question": "Quando apre?", "intent": "opening_hours"}])
    p = build_payload(chunk=c, total_chunks=1, document_id=1, domain_id=3, domain_name="d", title="t", url="u",
                      embedding_model="m", extra={"customer_id": "9", "content_type": "website"})
    assert (p["intent"], p["intent_confidence"], p["customer_id"], p["content_type"]) == ("opening_hours", 0.9, "9", "website")
    assert p["questions"][0]["question"] == "Quando apre?"
    assert p["entity_types"] == ["DEPARTMENT"] and p["entity_values"] == ["Radiologia"]    # senza `entities` si usano quelle del chunk


def test_payload_without_cognitor_metadata_has_empty_intent_fields():
    p = build_payload(chunk=_chunk(), total_chunks=1, document_id=1, domain_id=1, domain_name="d", title="t", url="u", embedding_model="m")
    assert p["intent"] is None and p["intent_confidence"] is None and p["questions"] == []
