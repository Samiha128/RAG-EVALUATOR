"""HTTP access to OpenAI-compatible providers, shared by embeddings and chat models."""

import threading
import time
from collections.abc import Callable, Mapping
from urllib.parse import urlsplit

import httpx

_TEMPORARY_ERRORS = {500, 502, 503, 504}
_MAX_RATE_LIMIT_WAIT = 120  # seconds; a longer wait means the daily limit is reached


class ProviderError(RuntimeError):
    """The provider could not be reached or did not return a usable result."""


# Each key is only ever sent to its own provider.
_KEY_VARIABLES = {
    "api.openai.com": "OPENAI_API_KEY",
    "api.groq.com": "GROQ_API_KEY",
    "api.jina.ai": "JINA_API_KEY",
    "generativelanguage.googleapis.com": "GEMINI_API_KEY",
}


def find_api_key(base_url: str, own_variable: str, env: Mapping[str, str]) -> str | None:
    """`own_variable` (e.g. GENERATION_API_KEY) wins, then the key of the provider."""
    if key := env.get(own_variable):
        return key
    variable = _KEY_VARIABLES.get(urlsplit(base_url).hostname or "")
    if variable is None:
        return None  # local servers such as Ollama need no key
    if key := env.get(variable):
        return key
    raise ProviderError(f"set {variable} (or {own_variable}) in the .env file")


class ProviderApi:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        *,
        requests_per_minute: int | None = None,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.api_key = api_key
        self.requests_per_minute = requests_per_minute
        self._base_url = base_url.rstrip("/")
        self._http = http or httpx.Client(timeout=120)
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def post(self, path: str, payload: dict) -> dict:
        return self.timed_post(path, payload)[0]

    def timed_post(self, path: str, payload: dict) -> tuple[dict, float]:
        """The response, and how many seconds the provider took to give it.

        Waiting for our turn and retries are not counted: they say something about the
        plan of the user, not about the speed of the model.
        """
        url = f"{self._base_url}/{path}"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        failures = rate_limited = 0
        while True:
            self._wait_for_turn()
            start = self._clock()
            try:
                response = self._http.post(url, json=payload, headers=headers)
            except httpx.TransportError as e:
                failures += 1
                if failures == 3:
                    raise ProviderError(f"cannot reach {url}: {e}") from e
                self._sleep(2 ** (failures - 1))
                continue
            if response.is_success:
                return self._read_json(response), self._clock() - start

            wait = None
            if response.status_code == 429:
                rate_limited += 1
                wait = _retry_after(response) or 2 ** (rate_limited - 1)
                if rate_limited == 8 or wait > _MAX_RATE_LIMIT_WAIT:
                    wait = None
            elif response.status_code in _TEMPORARY_ERRORS:
                failures += 1
                if failures < 3:
                    wait = 2 ** (failures - 1)
            # Anything else, such as a wrong key or model, will not fix itself.
            if wait is None:
                raise ProviderError(
                    f"request to {url} failed ({response.status_code}): {response.text[:300]}"
                )
            self._sleep(wait)

    def _wait_for_turn(self) -> None:
        if self.requests_per_minute is None:
            return
        with self._lock:  # the judge sends requests from several threads
            now = self._clock()
            turn = max(now, self._next_slot)
            self._next_slot = turn + 60 / self.requests_per_minute
        if turn > now:
            self._sleep(turn - now)

    @staticmethod
    def _read_json(response: httpx.Response) -> dict:
        try:
            body = response.json()
        except ValueError as e:
            raise ProviderError("the provider did not return JSON") from e
        if not isinstance(body, dict):
            raise ProviderError("the provider returned an unexpected response")
        return body


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return max(float(response.headers["retry-after"]), 0)
    except (KeyError, ValueError):
        return None
