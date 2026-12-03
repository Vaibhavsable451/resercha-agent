from app.services.knowledge_base import KnowledgeBase


def test_document_chunk_ids_are_stable_per_source():
    first = KnowledgeBase._document_ids("report.pdf", 3)

    assert first == KnowledgeBase._document_ids("report.pdf", 3)
    assert len(set(first)) == 3
    assert first != KnowledgeBase._document_ids("other-report.pdf", 3)
