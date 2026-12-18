"""Comprehensive unit & pipeline tests for Groq LLM integration (mocked + optional live)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from groq import APITimeoutError, AuthenticationError, BadRequestError, RateLimitError

from config.settings import settings
from core.context_builder import ContextBuilder
from core.rag_pipeline import DocumentRAGPipeline
from core.web_rag_pipeline import WebRAGPipeline
from services.llm_service import GroqProvider, LLMService, LLMUnavailableError
from services.query_router import QueryRouter
from services.tavily_search import WebSearchResponse, WebSearchResult
from services.vector_store import RetrievedChunk


def _mock_chat_completion(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


def _mock_stream_chunks(tokens: list[str]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=tok))])
        for tok in tokens
    ]


def test_groq_client_initialization_and_missing_key():
    provider = GroqProvider(api_key="", model="llama-3.3-70b-versatile")
    ok, msg = provider.is_available()
    assert not ok
    assert "GROQ_API_KEY" in msg

    with pytest.raises(LLMUnavailableError, match="missing"):
        provider.chat([{"role": "user", "content": "Hello"}])


def test_groq_non_streaming_and_streaming_responses():
    provider = GroqProvider(api_key="gsk_test_key", model="llama-3.3-70b-versatile")
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        _mock_chat_completion("Hello! I am powered by Groq."),
        iter(_mock_stream_chunks(["Streamed ", "Groq ", "answer."])),
    ]
    provider._client = mock_client

    llm = LLMService(provider=provider)
    resp = llm.chat([{"role": "user", "content": "Hi"}])
    assert resp == "Hello! I am powered by Groq."

    tokens = list(llm.stream_chat([{"role": "user", "content": "Stream test"}]))
    assert "".join(tokens) == "Streamed Groq answer."


def test_groq_invalid_api_key_not_retried():
    provider = GroqProvider(api_key="gsk_bad_key", model="llama-3.3-70b-versatile", max_retries=2)
    mock_client = MagicMock()
    fake_resp = httpx.Response(401, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
    mock_client.chat.completions.create.side_effect = AuthenticationError(
        "Invalid API Key", response=fake_resp, body=None
    )
    provider._client = mock_client

    with pytest.raises(LLMUnavailableError, match="authentication"):
        provider.chat([{"role": "user", "content": "Hi"}])
    assert mock_client.chat.completions.create.call_count == 1


def test_groq_rate_limit_retries_with_retry_after(monkeypatch):
    monkeypatch.setattr("services.llm_service.time.sleep", lambda _: None)
    provider = GroqProvider(api_key="gsk_test", model="llama-3.3-70b-versatile", max_retries=2)
    mock_client = MagicMock()
    fake_resp = httpx.Response(
        429,
        headers={"Retry-After": "1"},
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
    )
    mock_client.chat.completions.create.side_effect = [
        RateLimitError("Rate limit", response=fake_resp, body=None),
        _mock_chat_completion("Recovered after rate limit"),
    ]
    provider._client = mock_client

    result = provider.chat([{"role": "user", "content": "Retry test"}])
    assert result == "Recovered after rate limit"
    assert mock_client.chat.completions.create.call_count == 2


def test_groq_timeout_and_context_limit_errors(monkeypatch):
    monkeypatch.setattr("services.llm_service.time.sleep", lambda _: None)
    provider = GroqProvider(api_key="gsk_test", model="llama-3.3-70b-versatile", max_retries=1)
    mock_client = MagicMock()

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    mock_client.chat.completions.create.side_effect = APITimeoutError(request=req)
    provider._client = mock_client

    with pytest.raises(LLMUnavailableError, match="timed out"):
        provider.chat([{"role": "user", "content": "Timeout test"}])

    bad_resp = httpx.Response(400, request=req)
    mock_client.chat.completions.create.side_effect = BadRequestError(
        "context length exceeded", response=bad_resp, body=None
    )
    with pytest.raises(LLMUnavailableError, match="token limit"):
        provider.chat([{"role": "user", "content": "Huge prompt"}])


def test_groq_empty_response_and_interrupted_stream():
    provider = GroqProvider(api_key="gsk_test", model="llama-3.3-70b-versatile")
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _mock_chat_completion("   ")
    provider._client = mock_client

    with pytest.raises(LLMUnavailableError, match="empty"):
        provider.chat([{"role": "user", "content": "Empty"}])

    def _broken_stream():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Partial "))])
        raise APITimeoutError(request=httpx.Request("POST", "https://api.groq.com"))

    mock_client.chat.completions.create.return_value = _broken_stream()
    chunks = list(provider.stream_chat([{"role": "user", "content": "Interrupted"}]))
    assert chunks[0] == "Partial "
    assert "interrupted" in chunks[-1].lower()


def test_pdf_web_and_hybrid_rag_pipelines_with_mocked_groq():
    fake_chunks = [
        RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            filename="system_design.pdf",
            page_number=4,
            text="The system uses FAISS for local vector search.",
            score=0.92,
        )
    ]
    fake_retrieval = MagicMock()
    fake_retrieval.retrieve.return_value = fake_chunks

    fake_search = MagicMock()
    fake_search.search.return_value = WebSearchResponse(
        query="latest AI agents",
        results=[
            WebSearchResult(
                title="AI Agents 2026",
                url="https://example.com/agents",
                content="Modern AI agents use tool calling and MCP.",
                score=0.95,
            )
        ],
    )

    fake_image = MagicMock()
    fake_image.find_relevant_image.return_value = None

    provider = GroqProvider(api_key="gsk_test", model="llama-3.3-70b-versatile")
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        iter(_mock_stream_chunks(["PDF answer [system_design.pdf, p. 4]."])),
        iter(_mock_stream_chunks(["Web answer [AI Agents 2026](https://example.com/agents)."])),
        iter(_mock_stream_chunks(["Hybrid answer citing [system_design.pdf, p. 4] and web."])),
    ]
    provider._client = mock_client
    llm = LLMService(provider=provider)

    # Document RAG
    doc_pipe = DocumentRAGPipeline(retrieval_service=fake_retrieval, llm_service=llm)
    doc_out = "".join(doc_pipe.stream_answer("Explain the architecture", fake_chunks, []))
    assert "[system_design.pdf, p. 4]" in doc_out

    # Web & Hybrid RAG
    web_pipe = WebRAGPipeline(
        retrieval_service=fake_retrieval,
        search_service=fake_search,
        image_service=fake_image,
        llm_service=llm,
        router=QueryRouter(),
        context_builder=ContextBuilder(),
    )

    web_exec = web_pipe.prepare("What are the latest developments in AI agents?", [], has_documents=False)
    web_out = "".join(web_pipe.stream_response(web_exec))
    assert "https://example.com/agents" in web_out

    hybrid_exec = web_pipe.prepare(
        "Compare the technology in my PDF with the latest industry developments.",
        [{"role": "user", "content": "Earlier question"}, {"role": "assistant", "content": "Earlier answer"}],
        has_documents=True,
    )
    assert hybrid_exec.route.mode == "hybrid"
    hybrid_out = "".join(web_pipe.stream_response(hybrid_exec))
    assert "[system_design.pdf, p. 4]" in hybrid_out


def test_groq_model_filtering_fallback_and_reasoning_strip():
    assert GroqProvider.is_chat_model("openai/gpt-oss-120b")
    assert GroqProvider.is_chat_model("openai/gpt-oss-20b")
    assert not GroqProvider.is_chat_model("whisper-large-v3")
    assert not GroqProvider.is_chat_model("canopylabs/orpheus-v1-english")
    assert not GroqProvider.is_chat_model("meta-llama/llama-prompt-guard-2-86m")
    assert not GroqProvider.is_chat_model("openai/gpt-oss-safeguard-20b")

    # Automatic fallback when primary model is 404 / unavailable
    provider = GroqProvider(
        api_key="gsk_test",
        model="unavailable-model",
        fallback_model="openai/gpt-oss-20b",
    )
    mock_client = MagicMock()
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    bad_resp = httpx.Response(404, request=req)
    mock_client.chat.completions.create.side_effect = [
        BadRequestError("model_not_found", response=bad_resp, body=None),
        _mock_chat_completion("Fallback answer"),
    ]
    provider._client = mock_client

    out = provider.chat([{"role": "user", "content": "Hello"}])
    assert out == "Fallback answer"
    assert provider.active_model == "openai/gpt-oss-20b"

    # GPT-OSS streaming ignores delta.reasoning and yields only delta.content
    stream_with_reasoning = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, reasoning="internal thought"))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Final ", reasoning=None))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Answer", reasoning=None))]),
    ]
    mock_client.chat.completions.create.side_effect = None
    mock_client.chat.completions.create.return_value = iter(stream_with_reasoning)
    streamed = "".join(provider.stream_chat([{"role": "user", "content": "Hello"}]))
    assert streamed == "Final Answer"
    assert "internal thought" not in streamed


def test_pipeline_records_single_error_and_gates_image_search():
    fake_retrieval = MagicMock()
    fake_retrieval.retrieve.return_value = []
    fake_search = MagicMock()
    fake_image = MagicMock()

    provider = GroqProvider(api_key="", model="openai/gpt-oss-120b")
    pipe = WebRAGPipeline(
        retrieval_service=fake_retrieval,
        search_service=fake_search,
        image_service=fake_image,
        llm_service=LLMService(provider=provider),
        router=QueryRouter(),
        context_builder=ContextBuilder(),
    )

    exec_doc = pipe.prepare("Summarize my uploaded PDF.", [], has_documents=True)
    assert exec_doc.route.mode == "document_only"
    fake_search.search.assert_not_called()
    fake_image.find_relevant_image.assert_not_called()

    out = "".join(pipe.stream_response(exec_doc))
    assert out == ""
    assert exec_doc.error_message is not None
    assert len(exec_doc.errors) == 0


@pytest.mark.skipif(not settings.groq_api_key, reason="GROQ_API_KEY not set in .env")
def test_live_groq_completion_and_model_discovery():
    llm = LLMService()
    models = llm.list_models(force_refresh=True)
    assert len(models) >= 1
    assert all(GroqProvider.is_chat_model(m) for m in models)

    ok, msg = llm.verify_model(settings.groq_model)
    assert ok, msg

    reply = llm.chat([{"role": "user", "content": "Reply with exactly: GROQ_OK"}], max_tokens=100)
    assert "GROQ_OK" in reply

    streamed = "".join(
        llm.stream_chat([{"role": "user", "content": "Reply with exactly: STREAM_OK"}], max_tokens=100)
    )
    assert "STREAM_OK" in streamed
