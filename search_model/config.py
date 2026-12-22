"""Load config/*.yaml and the optional .env file."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / "config" / name).read_text(encoding="utf-8"))


def load_config() -> dict:
    cfg = load_yaml("search.yaml")
    cfg["paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    return cfg


def secret(name: str) -> str:
    """Value of an environment variable, or of the same line in .env. Never printed or logged."""
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"
    for line in env.read_text(encoding="utf-8").splitlines() if env.exists() else []:
        key, _, value = line.partition("=")
        if key.strip() == name and value.strip():
            return value.strip().strip("\"'")
    raise SystemExit(f"{name} is not set (environment or .env, see .env.example)")
