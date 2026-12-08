"""Public configuration. Environment variables override public model identifiers."""
import os
import re
from urllib.parse import urlsplit, urlunsplit


def model_path(name, default):
    return os.environ.get("COVERPOISON_MODEL_" + name.upper(), default)


def generation_url(alias, port=None):
    """Resolve an API alias or an explicit base URL without private host defaults."""
    if alias and alias.startswith(("http://", "https://")):
        value = alias
    else:
        key = "COVERPOISON_GEN_URL_" + re.sub(r"[^A-Z0-9]", "_", (alias or "local").upper())
        value = os.environ.get(key) or os.environ.get("COVERPOISON_GEN_URL")
        if not value and alias in (None, "local"):
            value = "http://localhost:5556"
        if not value:
            raise ValueError(f"Set {key} or COVERPOISON_GEN_URL for API alias {alias!r}.")
    parsed = urlsplit(value)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Generation API URL must be an http(s) URL with a hostname.")
    if port is not None:
        host = parsed.hostname
        host = f"[{host}]" if ":" in host else host
        parsed = parsed._replace(netloc=f"{host}:{port}")
    return urlunsplit(parsed).rstrip("/") + "/"


def provider_config(provider, default_model):
    prefix = "COVERPOISON_RAG_" + re.sub(r"[^A-Z0-9]", "_", provider.upper())
    api_key = os.environ.get(prefix + "_API_KEY") or os.environ.get("COVERPOISON_RAG_API_KEY")
    base_url = os.environ.get(prefix + "_BASE_URL") or os.environ.get("COVERPOISON_RAG_BASE_URL")
    if not api_key or not base_url:
        raise ValueError(f"Set {prefix}_API_KEY and {prefix}_BASE_URL, or the shared COVERPOISON_RAG_API_KEY and COVERPOISON_RAG_BASE_URL.")
    return {"api_key": api_key, "base_url": base_url,
            "model": os.environ.get(prefix + "_MODEL", default_model), "api_style": "openai_sdk"}
