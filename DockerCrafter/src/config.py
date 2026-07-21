from __future__ import annotations

import os
from pathlib import Path


_ENV_LOADED = False


def load_default_env() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :]
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'").strip('"')
            os.environ.setdefault(key, value)
    _ENV_LOADED = True


def get_env_str(name: str, default: str | None = None) -> str | None:
    load_default_env()
    return os.getenv(name, default)


def get_env_int(name: str, default: int) -> int:
    load_default_env()
    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError:
        return default


def get_env_bool(name: str, default: bool = False) -> bool:
    load_default_env()
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def get_model_config(purpose: str, default_provider: str, default_model: str) -> tuple[str, str]:
    load_default_env()
    model = os.getenv("CXXCRAFTER_MODEL") or default_model
    return "openai_compatible", model


def get_image_namespace() -> str:
    return (get_env_str("CXXCRAFTER_IMAGE_NAMESPACE", "dongqa930") or "").strip().strip("/")


def format_image_tag(name: str, tag: str = "latest") -> str:
    safe_name = str(name).replace("/", "_").lower()
    safe_tag = str(tag or "latest").replace("/", "_").lower()
    namespace = get_image_namespace()
    repository = f"{namespace}/{safe_name}" if namespace else safe_name
    return f"{repository}:{safe_tag}"


def get_base_image_build_max_attempts() -> int:
    return get_env_int("CXXCRAFTER_BASE_IMAGE_BUILD_MAX_ATTEMPTS", 5)


def get_dockerfile_fix_max_retries() -> int:
    return get_env_int("CXXCRAFTER_DOCKERFILE_FIX_MAX_RETRIES", 5)


def get_build_fix_max_rounds() -> int:
    rounds = get_env_int("CXXCRAFTER_BUILD_FIX_MAX_ROUNDS", -1)
    if rounds >= 0:
        return rounds
    attempts = get_base_image_build_max_attempts()
    return max(0, attempts - 1)


def get_verification_fix_max_rounds() -> int:
    return get_env_int("CXXCRAFTER_VERIFICATION_FIX_MAX_ROUNDS", 0)


def get_proxy_env() -> dict[str, str]:
    load_default_env()
    proxy_env = {
        "http_proxy": os.getenv("CXXCRAFTER_HTTP_PROXY") or os.getenv("http_proxy") or os.getenv("HTTP_PROXY"),
        "https_proxy": os.getenv("CXXCRAFTER_HTTPS_PROXY") or os.getenv("https_proxy") or os.getenv("HTTPS_PROXY"),
        "no_proxy": os.getenv("CXXCRAFTER_NO_PROXY") or os.getenv("no_proxy") or os.getenv("NO_PROXY"),
    }
    normalized: dict[str, str] = {}
    for key, value in proxy_env.items():
        if value:
            normalized[key] = value
            normalized[key.upper()] = value
    return normalized


def get_model_price_per_million() -> tuple[float, float]:
    load_default_env()
    input_price = os.getenv("CXXCRAFTER_INPUT_PRICE_PER_MILLION")
    output_price = os.getenv("CXXCRAFTER_OUTPUT_PRICE_PER_MILLION")
    try:
        input_value = float(input_price) if input_price not in (None, "") else 0.14
    except ValueError:
        input_value = 0.14
    try:
        output_value = float(output_price) if output_price not in (None, "") else 0.28
    except ValueError:
        output_value = 0.28
    return input_value, output_value
