"""Gemini request pacing without any network calls."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from types import SimpleNamespace

from google.genai.errors import APIError
from langchain_google_genai import ChatGoogleGenerativeAI

from scout.graph import GEMINI_RATE_LIMITER, GeminiRateLimiter, gemini_retry_delay
from scout import runtime


def test_shared_rolling_window_is_thread_safe_and_waits_for_expiry():
    now = [0.0]
    clock_lock = Lock()
    waits = []

    def clock():
        with clock_lock:
            return now[0]

    def advance(seconds):
        waits.append(seconds)
        with clock_lock:
            now[0] += seconds

    limiter = GeminiRateLimiter(clock=clock, sleeper=advance)
    with ThreadPoolExecutor(max_workers=24) as workers:
        granted = list(workers.map(lambda _: limiter.acquire(blocking=False), range(24)))
    assert sum(granted) == 12
    assert limiter.acquire()
    assert waits == [60.0]


def test_server_retry_delay_precedes_application_backoff():
    response = SimpleNamespace(headers={"Retry-After": "37"})
    error = APIError(429, {"error": {"code": 429}}, response=response)
    assert gemini_retry_delay(error, 1) == 37
    body_error = APIError(429, {"error": {"code": 429, "details": [
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "17s"}]}},
        response=SimpleNamespace(headers={}))
    assert gemini_retry_delay(body_error, 2) == 17
    assert gemini_retry_delay(APIError(503, {"error": {"code": 503}}), 2) == 2


def test_live_model_uses_one_shared_limiter_and_disables_sdk_retries():
    model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key="synthetic",
                                   max_retries=0, rate_limiter=GEMINI_RATE_LIMITER)
    assert model.rate_limiter is GEMINI_RATE_LIMITER
    assert model.max_retries == 0


def test_runtime_passes_the_same_limited_model_to_every_graph_stage(monkeypatch):
    created = {}

    class FakeModel:
        def __init__(self, **kwargs):
            created.update(kwargs)

        def with_structured_output(self, *args, **kwargs):
            return self

    monkeypatch.setattr(runtime, "ChatGoogleGenerativeAI", FakeModel)
    monkeypatch.setattr(runtime, "build_graph", lambda parse, **kwargs: kwargs)
    graph_args = runtime.make_graph("synthetic", search=lambda *a, **k: {},
                                    source_label="live test", enable_expansion=False,
                                    approve_plan=False)
    assert created["rate_limiter"] is GEMINI_RATE_LIMITER
    assert created["max_retries"] == 0
    assert graph_args["retrieval_model"] is graph_args["extraction_model"]
    assert graph_args["retrieval_model"] is graph_args["narrative_model"]
