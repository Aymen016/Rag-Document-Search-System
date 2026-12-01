import json
import logging

import pytest

import config
from generation.answer import NO_CONFIDENT_ANSWER, SERVICE_UNAVAILABLE, answer_once, generate_answer
from observability import JsonFormatter, log_event, new_request_id, request_id_var


class _Retriever:
    def __init__(self, fail=False):
        self.fail = fail

    def search(self, query, top_k, **kw):
        if self.fail:
            raise ConnectionError("chroma unavailable")
        return [{"text": "Pods restart.", "doc_title": "Pods", "section_path": "A", "source_path": "p.md",
                 "page_number": None, "fused_score": 0.9}]


class _Reranker:
    def __init__(self, score=0.9):
        self.score = score

    def rerank(self, query, candidates, top_k):
        for c in candidates:
            c["rerank_score"] = self.score
        return candidates[:top_k]


class _LLM:
    last_usage = {"input_tokens": 120, "output_tokens": 30}

    def stream(self, messages, temperature=0.0):
        yield "Pods restart [1]."


class _LLMDown:
    def stream(self, messages, temperature=0.0):
        raise TimeoutError("request timed out")
        yield  # pragma: no cover


class _LLMDiesMidStream:
    def stream(self, messages, temperature=0.0):
        yield "Pods "
        raise ConnectionError("connection reset")


def _events(retriever, reranker, llm):
    return list(generate_answer("what restarts?", retriever, reranker, llm))


def test_happy_path_still_works():
    types = [e["type"] for e in _events(_Retriever(), _Reranker(), _LLM())]
    assert types == ["chunks", "token", "done"]


def test_llm_outage_returns_error_event_not_exception():
    events = _events(_Retriever(), _Reranker(), _LLMDown())
    assert [e["type"] for e in events] == ["chunks", "error"]
    assert events[-1]["reason"] == "llm_unavailable"
    assert events[-1]["text"] == SERVICE_UNAVAILABLE


def test_llm_dying_mid_stream_is_reported():
    events = _events(_Retriever(), _Reranker(), _LLMDiesMidStream())
    assert [e["type"] for e in events] == ["chunks", "token", "error"]


def test_retrieval_failure_returns_error_event():
    events = _events(_Retriever(fail=True), _Reranker(), _LLM())
    assert [e["type"] for e in events] == ["error"]
    assert events[0]["reason"] == "retrieval_failed"


def test_low_confidence_still_refuses_without_calling_llm():
    events = _events(_Retriever(), _Reranker(score=0.0), _LLMDown())
    assert events[-1]["type"] == "refused"
    assert events[-1]["text"] == NO_CONFIDENT_ANSWER


def test_answer_once_raises_so_the_eval_can_retry():
    with pytest.raises(RuntimeError, match="llm_unavailable"):
        answer_once("q", _Retriever(), _Reranker(), _LLMDown())


def test_answered_request_logs_latency_and_tokens(caplog):
    with caplog.at_level(logging.INFO, logger="rag"):
        caplog.set_level(logging.INFO, logger="rag")
        logging.getLogger("rag").propagate = True
        _events(_Retriever(), _Reranker(), _LLM())
    rec = next(r for r in caplog.records if r.getMessage() == "chat_answered")
    assert rec.fields["input_tokens"] == 120
    assert rec.fields["output_tokens"] == 30
    assert rec.fields["retrieval_ms"] >= 0 and rec.fields["llm_ms"] >= 0


def test_json_formatter_carries_request_id():
    record = logging.LogRecord("rag", logging.INFO, __file__, 1, "chat_answered", (), None)
    record.fields = {"llm_ms": 12.5}
    token = request_id_var.set("abc123")
    try:
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert line["event"] == "chat_answered" and line["request_id"] == "abc123" and line["llm_ms"] == 12.5


def test_request_ids_are_short_and_unique():
    ids = {new_request_id() for _ in range(50)}
    assert len(ids) == 50 and all(len(i) == 12 for i in ids)


def test_reliability_defaults():
    assert config.LLM_TIMEOUT_SECONDS > 0 and config.LLM_MAX_RETRIES >= 1


def test_log_event_does_not_raise_when_unconfigured():
    log_event("noop", detail="x")
