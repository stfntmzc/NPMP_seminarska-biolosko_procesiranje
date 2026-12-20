"""Odjemalci za jezikovne modele.

Oznaka modela je niz '<ponudnik>:<model>':

    anthropic:claude-sonnet-4-5     kljuc v ANTHROPIC_API_KEY
    openai:gpt-4.1                  kljuc v OPENAI_API_KEY
    ollama:llama3.1:8b              lokalno, privzeto http://localhost:11434
    mock:flaky                      lokalni ponarejeni model (brez omrezja)

Kljuci se berejo iz okolja ali iz datoteke .env v korenu projekta
(.env je v .gitignore, predloga je .env.example).

Odgovori se kesirajo v runs/_cache (tudi ta imenik je v .gitignore). Kljuc
kesa vsebuje indeks ponovitve, zato so ponovitve razlicni vzorci, ponovni
zagon istega poskusa pa ne porabi zetonov.

Namenoma brez knjiznic SDK: samo urllib iz standardne knjiznice, da ima
projekt cim manj odvisnosti in da je ravnanje z napakami na enem mestu.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = ROOT / "runs" / "_cache"
ANTHROPIC_VERSION = "2023-06-01"


def load_dotenv(path: Path | None = None) -> None:
    """Preprosto branje .env (KLJUC=vrednost); obstojecih spremenljivk ne povozi."""
    path = path or (ROOT / ".env")
    if not path.exists():
        return
    for vrstica in path.read_text(encoding="utf-8").splitlines():
        vrstica = vrstica.strip()
        if not vrstica or vrstica.startswith("#") or "=" not in vrstica:
            continue
        kljuc, _, vrednost = vrstica.partition("=")
        os.environ.setdefault(kljuc.strip(), vrednost.strip().strip('"').strip("'"))


@dataclass
class Response:
    text: str = ""
    provider: str = ""
    model: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency: float = 0.0
    cached: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.text.strip())

    def to_dict(self) -> dict:
        return {"provider": self.provider, "model": self.model,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "latency": round(self.latency, 3), "cached": self.cached,
                "error": self.error, "chars": len(self.text)}


class Cache:
    def __init__(self, directory: Path | str = DEFAULT_CACHE, enabled: bool = True):
        self.dir, self.enabled = Path(directory), enabled
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(**parts) -> str:
        blob = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:40]

    def get(self, key: str) -> Response | None:
        if not self.enabled:
            return None
        f = self.dir / f"{key}.json"
        if not f.exists():
            return None
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            return None
        return Response(text=d.get("text", ""), provider=d.get("provider", ""),
                        model=d.get("model", ""), prompt_tokens=d.get("prompt_tokens"),
                        completion_tokens=d.get("completion_tokens"),
                        latency=d.get("latency", 0.0), cached=True, error=d.get("error"))

    def put(self, key: str, r: Response) -> None:
        if not self.enabled:
            return
        (self.dir / f"{key}.json").write_text(json.dumps(
            {"text": r.text, "provider": r.provider, "model": r.model,
             "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
             "latency": r.latency, "error": r.error},
            ensure_ascii=False, indent=1), encoding="utf-8")


def _post(url: str, payload: dict, headers: dict, timeout: float = 180.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class Client:
    provider = "base"

    def __init__(self, model: str, temperature: float = 0.7, max_tokens: int = 4000):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    def _call(self, system: str, messages: list[dict]) -> Response:
        raise NotImplementedError

    def complete(self, system: str, messages: list[dict], cache: Cache | None = None,
                 variant: int = 0, retries: int = 3) -> Response:
        key = Cache.key(provider=self.provider, model=self.model, system=system,
                        messages=messages, temperature=self.temperature,
                        max_tokens=self.max_tokens, variant=variant)
        if cache is not None:
            zadetek = cache.get(key)
            if zadetek is not None and zadetek.error is None:
                return zadetek

        zadnji: Response | None = None
        for poskus in range(retries):
            t0 = time.time()
            try:
                r = self._call(system, messages)
            except Exception as exc:
                r = Response(error=f"{type(exc).__name__}: {exc}")
            r.latency = time.time() - t0
            r.provider, r.model = self.provider, self.model
            zadnji = r
            if r.ok:
                if cache is not None:
                    cache.put(key, r)
                return r
            if r.error and "manjka spremenljivka okolja" in r.error:
                return r                      # brez kljuca ponavljanje nima smisla
            if poskus < retries - 1:
                time.sleep(2.0 * (poskus + 1))
        return zadnji or Response(provider=self.provider, model=self.model, error="ni odgovora")


class Anthropic(Client):
    provider = "anthropic"

    def _call(self, system: str, messages: list[dict]) -> Response:
        kljuc = os.environ.get("ANTHROPIC_API_KEY")
        if not kljuc:
            return Response(error="manjka spremenljivka okolja ANTHROPIC_API_KEY")
        d = _post("https://api.anthropic.com/v1/messages",
                  {"model": self.model, "max_tokens": self.max_tokens,
                   "temperature": self.temperature, "system": system, "messages": messages},
                  {"content-type": "application/json", "x-api-key": kljuc,
                   "anthropic-version": ANTHROPIC_VERSION})
        besedilo = "".join(b.get("text", "") for b in d.get("content", [])
                           if b.get("type") == "text")
        u = d.get("usage", {})
        return Response(text=besedilo, prompt_tokens=u.get("input_tokens"),
                        completion_tokens=u.get("output_tokens"))


class OpenAI(Client):
    provider = "openai"

    def _call(self, system: str, messages: list[dict]) -> Response:
        kljuc = os.environ.get("OPENAI_API_KEY")
        if not kljuc:
            return Response(error="manjka spremenljivka okolja OPENAI_API_KEY")
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        glave = {"content-type": "application/json", "authorization": f"Bearer {kljuc}"}
        payload = {"model": self.model,
                   "messages": [{"role": "system", "content": system}] + messages,
                   "temperature": self.temperature,
                   "max_completion_tokens": self.max_tokens}
        try:
            d = _post(f"{base}/chat/completions", payload, glave)
        except urllib.error.HTTPError as exc:
            telo = exc.read().decode("utf-8", "replace")
            # novejsi modeli ne sprejmejo temperature oziroma max_completion_tokens
            if "max_completion_tokens" in telo or "temperature" in telo:
                payload.pop("temperature", None)
                payload["max_tokens"] = payload.pop("max_completion_tokens", self.max_tokens)
                d = _post(f"{base}/chat/completions", payload, glave)
            else:
                raise RuntimeError(f"HTTP {exc.code}: {telo[:400]}") from exc
        sporocilo = (d.get("choices") or [{}])[0].get("message") or {}
        u = d.get("usage", {})
        return Response(text=sporocilo.get("content") or "",
                        prompt_tokens=u.get("prompt_tokens"),
                        completion_tokens=u.get("completion_tokens"))


class Ollama(Client):
    provider = "ollama"

    def _call(self, system: str, messages: list[dict]) -> Response:
        base = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        d = _post(f"{base}/api/chat",
                  {"model": self.model,
                   "messages": [{"role": "system", "content": system}] + messages,
                   "stream": False,
                   "options": {"temperature": self.temperature, "num_predict": self.max_tokens}},
                  {"content-type": "application/json"})
        return Response(text=(d.get("message") or {}).get("content") or "",
                        prompt_tokens=d.get("prompt_eval_count"),
                        completion_tokens=d.get("eval_count"))


class Mock(Client):
    """Lokalni ponarejeni model; `model` je ime profila (glej bench/mock.py)."""

    provider = "mock"
    _variant = 0

    def _call(self, system: str, messages: list[dict]) -> Response:
        from .mock import answer

        prvi = messages[0]["content"] if messages else ""
        besedilo = answer(prvi, profile=self.model, variant=self._variant,
                          is_repair=len(messages) > 1)
        return Response(text=besedilo, prompt_tokens=len(prvi) // 4,
                        completion_tokens=len(besedilo) // 4)

    def complete(self, system, messages, cache=None, variant: int = 0, retries: int = 1):
        self._variant = variant
        return super().complete(system, messages, cache=cache, variant=variant, retries=1)


PROVIDERS = {"anthropic": Anthropic, "openai": OpenAI, "ollama": Ollama, "mock": Mock}


def make_client(spec: str, temperature: float = 0.7, max_tokens: int = 4000) -> Client:
    """spec oblike '<ponudnik>:<model>', npr. 'anthropic:claude-sonnet-4-5'."""
    load_dotenv()
    if ":" not in spec:
        raise ValueError(f"neveljavna oznaka '{spec}'; pricakovano '<ponudnik>:<model>', "
                         f"ponudniki: {', '.join(PROVIDERS)}")
    ponudnik, model = spec.split(":", 1)
    if ponudnik not in PROVIDERS:
        raise ValueError(f"neznan ponudnik '{ponudnik}'; na voljo: {', '.join(PROVIDERS)}")
    return PROVIDERS[ponudnik](model, temperature=temperature, max_tokens=max_tokens)