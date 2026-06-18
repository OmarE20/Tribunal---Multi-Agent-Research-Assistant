"""Environment-driven configuration with graceful, key-aware defaults.

The guiding rule (from the spec): everything is key-gated and degrades gracefully.
With no keys at all, every provider resolves to its offline/deterministic variant so
the pipeline, tests, and eval run with no network and no spend. Supplying a key
upgrades exactly that layer. Resolution is explicit and logged via `describe()`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

try:  # python-dotenv is a hard dep, but keep import defensive for minimal installs
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass


def _env(name: str, default: str | None = None) -> str | None:
    val = os.environ.get(name)
    return val if (val is not None and val.strip() != "") else default


@dataclass
class Settings:
    # LLM
    llm_provider: str  # openai | anthropic | offline
    openai_api_key: str | None
    openai_model: str
    openai_judge_model: str
    embedding_model: str
    anthropic_api_key: str | None
    anthropic_model: str

    # Search
    search_provider: str  # tavily | brave | offline
    tavily_api_key: str | None
    brave_api_key: str | None

    # Embeddings / vector store
    embedder: str  # openai | local | hashing
    chroma_dir: str | None

    # Server
    api_host: str
    api_port: int
    cors_origins: list[str] = field(default_factory=list)

    # ---- resolution -------------------------------------------------------- #
    @classmethod
    def load(cls) -> "Settings":
        openai_key = _env("OPENAI_API_KEY")
        anthropic_key = _env("ANTHROPIC_API_KEY")
        tavily_key = _env("TAVILY_API_KEY")
        brave_key = _env("BRAVE_SEARCH_API_KEY") or _env("BRAVE_API_KEY")

        llm = (_env("TRIBUNAL_LLM_PROVIDER") or "").lower()
        if llm not in {"openai", "anthropic", "offline"}:
            llm = "openai" if openai_key else "anthropic" if anthropic_key else "offline"

        search = (_env("TRIBUNAL_SEARCH_PROVIDER") or "").lower()
        if search not in {"tavily", "brave", "offline"}:
            search = "tavily" if tavily_key else "brave" if brave_key else "offline"

        embedder = (_env("TRIBUNAL_EMBEDDER") or "").lower()
        if embedder not in {"openai", "local", "hashing"}:
            embedder = "openai" if openai_key else "hashing"

        origins = [o.strip() for o in (_env("TRIBUNAL_CORS_ORIGINS") or "").split(",") if o.strip()]
        if not origins:
            origins = ["http://localhost:5173", "http://127.0.0.1:5173"]

        return cls(
            llm_provider=llm,
            openai_api_key=openai_key,
            openai_model=_env("TRIBUNAL_OPENAI_MODEL", "gpt-4o"),
            openai_judge_model=_env("TRIBUNAL_OPENAI_JUDGE_MODEL", "gpt-4o-mini"),
            embedding_model=_env("TRIBUNAL_EMBEDDING_MODEL", "text-embedding-3-small"),
            anthropic_api_key=anthropic_key,
            anthropic_model=_env("TRIBUNAL_ANTHROPIC_MODEL", "claude-sonnet-4-6"),
            search_provider=search,
            tavily_api_key=tavily_key,
            brave_api_key=brave_key,
            embedder=embedder,
            chroma_dir=_env("TRIBUNAL_CHROMA_DIR"),
            api_host=_env("TRIBUNAL_API_HOST", "127.0.0.1"),
            api_port=int(_env("TRIBUNAL_API_PORT", "8000")),
            cors_origins=origins,
        )

    def describe(self) -> dict[str, str]:
        """Human-readable summary of what's active — printed by the CLI/server on boot."""
        return {
            "llm_provider": self.llm_provider,
            "llm_model": self.openai_model if self.llm_provider == "openai" else self.anthropic_model,
            "judge_model": self.openai_judge_model if self.llm_provider == "openai" else self.anthropic_model,
            "search_provider": self.search_provider,
            "embedder": self.embedder,
            "chroma": self.chroma_dir or "in-memory (ephemeral)",
            "offline_mode": str(self.llm_provider == "offline" and self.search_provider == "offline"),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.load()


def reset_settings_cache() -> None:
    """Tests flip env vars then call this to force re-resolution."""
    get_settings.cache_clear()
