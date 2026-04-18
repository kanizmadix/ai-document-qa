"""Tests for SQLite storage layer."""

from datetime import datetime

from models import ChatTurn, Citation


def test_register_and_list_documents(tmp_db):
    rec = tmp_db.register_document(filename="a.txt", total_chunks=2, file_size=10)
    assert rec.id
    items = tmp_db.list_documents()
    assert any(i.id == rec.id for i in items)


def test_session_lifecycle(tmp_db):
    sess = tmp_db.create_session("Demo")
    assert sess.id
    fetched = tmp_db.get_session(sess.id)
    assert fetched and fetched.name == "Demo"
    assert tmp_db.delete_session(sess.id) is True
    assert tmp_db.get_session(sess.id) is None


def test_attach_document_to_session(tmp_db):
    sess = tmp_db.create_session("S")
    rec = tmp_db.register_document(filename="b.txt", total_chunks=1, file_size=5)
    tmp_db.attach_document_to_session(sess.id, rec.id)
    fetched = tmp_db.get_session(sess.id)
    assert rec.id in fetched.document_ids


def test_chat_history_roundtrip(tmp_db):
    sess = tmp_db.create_session("Chat")
    cit = Citation(
        excerpt="hello",
        doc_id="d1",
        doc_filename="a.txt",
        similarity=0.9,
        chunk_index=0,
    )
    turn = ChatTurn(
        session_id=sess.id,
        question="Hi?",
        answer="There.",
        citations=[cit],
        created_at=datetime.utcnow(),
    )
    saved = tmp_db.save_chat_turn(turn)
    assert saved.id is not None
    history = tmp_db.get_chat_history(sess.id)
    assert len(history) == 1
    assert history[0].citations[0].doc_filename == "a.txt"
    n = tmp_db.clear_chat_history(sess.id)
    assert n == 1
    assert tmp_db.get_chat_history(sess.id) == []
