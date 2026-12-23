"""Configuration loading and project paths."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"

CLASSES: tuple[str, ...] = ("one", "peace", "ok", "rock", "other")
COMMAND_CLASSES: tuple[str, ...] = ("one", "peace", "ok", "rock")
OTHER = "other"


@dataclass
class Config:
    raw: dict[str, Any]

    @property
    def data_dir(self) -> Path:
        return Path(self.raw["paths"]["data_dir"])

    @property
    def models_dir(self) -> Path:
        return self._project_path(self.raw["paths"]["models_dir"])

    @property
    def reports_dir(self) -> Path:
        return self._project_path(self.raw["paths"]["reports_dir"])

    @property
    def classes(self) -> list[str]:
        return list(self.raw.get("classes", CLASSES))

    @property
    def commands(self) -> dict[str, dict[str, Any]]:
        return self.raw["commands"]

    @property
    def trigger(self) -> dict[str, Any]:
        return self.raw["trigger"]

    @property
    def swipe(self) -> dict[str, Any]:
        return self.raw.get("swipe") or {"enabled": False}

    @property
    def camera(self) -> dict[str, Any]:
        return self.raw["camera"]

    @property
    def app(self) -> dict[str, Any]:
        return self.raw["app"]

    @staticmethod
    def _project_path(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def resolve(self, p: str) -> Path:
        return self._project_path(p)


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        return Config(yaml.safe_load(f))
