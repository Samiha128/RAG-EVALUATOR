import httpx
import pytest

from ragscope.provider_api import ProviderApi, ProviderError, find_api_key

OPENAI = "https://api.openai.com/v1"
OLLAMA = "http://localhost:11434/v1"


def make(*replies, **kw):
    """An API that gives `replies` in order: a status, an exception or a JSON body."""
    replies = list(replies)
    requests, sleeps = [], []

    def handler(request):
        requests.append(request)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        if isinstance(reply, int):
            return httpx.Response(reply, text="nope")
        return httpx.Response(200, json=reply)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return ProviderApi("http://test/v1/", http=http, sleep=sleeps.append, **kw), requests, sleeps


def test_url_and_key():
    api, requests, _ = make({"ok": 1}, api_key="k")
    assert api.post("things", {}) == {"ok": 1}
    assert str(requests[0].url) == "http://test/v1/things"
    assert requests[0].headers["authorization"] == "Bearer k"


def test_temporary_errors_are_retried():
    api, _, sleeps = make(503, httpx.ConnectError("down"), {"ok": 1})
    assert api.post("x", {}) == {"ok": 1}
    assert sleeps == [1, 2]


@pytest.mark.parametrize("failure", [503, httpx.ConnectError("down")])
def test_gives_up_after_max_attempts(failure):
    api, requests, _ = make(*[failure] * 5)
    with pytest.raises(ProviderError):
        api.post("x", {})
    assert len(requests) == 3


def limited(seconds):
    return httpx.Response(429, headers={"retry-after": str(seconds)}, text="slow down")


def test_rate_limit_waits_as_long_as_the_provider_asks():
    api, _, sleeps = make(*[limited(7.5)] * 5, {"ok": 1})
    assert api.post("x", {}) == {"ok": 1}
    assert sleeps == [7.5] * 5


def test_daily_limit_fails_immediately():
    api, _, sleeps = make(limited(3600))
    with pytest.raises(ProviderError, match="slow down"):
        api.post("x", {})
    assert sleeps == []


def test_endless_rate_limit_gives_up():
    api, requests, _ = make(*[limited(1)] * 20)
    with pytest.raises(ProviderError):
        api.post("x", {})
    assert len(requests) == 8


def test_requests_are_spaced_and_waiting_is_not_counted_as_latency():
    now = [100.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    def handler(request):
        now[0] += 2  # the model takes 2 seconds
        return httpx.Response(200, json={})

    api = ProviderApi(
        "http://test",
        requests_per_minute=6,
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=sleep,
        clock=lambda: now[0],
    )
    assert [api.timed_post("x", {})[1] for _ in range(3)] == [2, 2, 2]
    assert sleeps == [8, 8]  # one request every 10 seconds


def test_wrong_key_is_not_retried():
    api, requests, _ = make(401)
    with pytest.raises(ProviderError, match="401"):
        api.post("x", {})
    assert len(requests) == 1


def test_non_object_json_is_rejected():
    api, _, _ = make([1])
    with pytest.raises(ProviderError):
        api.post("x", {})


def test_openai_requires_a_key():
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        find_api_key(OPENAI, "MY_KEY", {"OPENAI_API_KEY": ""})
    assert find_api_key(OPENAI, "MY_KEY", {"OPENAI_API_KEY": "o"}) == "o"
    assert find_api_key(OPENAI, "MY_KEY", {"OPENAI_API_KEY": "o", "MY_KEY": "m"}) == "m"


def test_openai_key_is_never_sent_to_another_server():
    assert find_api_key(OLLAMA, "MY_KEY", {"OPENAI_API_KEY": "o"}) is None
    assert find_api_key("https://api.openai.com.evil.io", "MY_KEY", {"OPENAI_API_KEY": "o"}) is None
    assert find_api_key(OLLAMA, "MY_KEY", {"MY_KEY": "m"}) == "m"


def test_each_key_only_goes_to_its_own_provider():
    env = {"GROQ_API_KEY": "g", "JINA_API_KEY": "j", "GEMINI_API_KEY": "m"}
    gemini = "https://generativelanguage.googleapis.com/v1beta/openai"
    assert find_api_key("https://api.groq.com/openai/v1", "MY_KEY", env) == "g"
    assert find_api_key("https://api.jina.ai/v1", "MY_KEY", env) == "j"
    assert find_api_key(gemini, "MY_KEY", env) == "m"
    assert find_api_key("https://api.groq.com.evil.io/v1", "MY_KEY", env) is None
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        find_api_key(OPENAI, "MY_KEY", env)
