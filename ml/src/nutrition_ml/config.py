"""Config loading (YAML) and class definitions."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "v1.yaml"


class Node(dict):
    """dict with attribute access (cfg.train.batch_size)."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Node({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def _set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> Node:
    """Load a YAML config. `overrides` are "a.b=value" strings (value parsed as YAML)."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    for ov in overrides or ():
        key, _, val = ov.partition("=")
        if not _:
            raise ValueError(f"override must look like key=value, got {ov!r}")
        _set_dotted(raw, key.strip(), yaml.safe_load(val))
    cfg = _wrap(raw)
    cfg["config_path"] = str(path)
    return cfg


def resolve_path(p: str | Path) -> Path:
    """Expand ~ and make relative paths relative to the project root."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass(frozen=True)
class ClassSpace:
    foods: tuple[str, ...]
    plates: tuple[str, ...]
    food_names_fa: dict[str, str] = field(default_factory=dict, hash=False, compare=False)

    @property
    def n_foods(self) -> int:
        return len(self.foods)

    @property
    def n_plates(self) -> int:
        return len(self.plates)

    @property
    def food_to_idx(self) -> dict[str, int]:
        return {f: i for i, f in enumerate(self.foods)}

    @property
    def plate_to_idx(self) -> dict[str, int]:
        return {p: i for i, p in enumerate(self.plates)}

    @property
    def unknown_food(self) -> int:
        """Index meaning "food class unknown" for the volume net's embedding."""
        return self.n_foods

    @property
    def unknown_plate(self) -> int:
        return self.n_plates

    def normalize_food(self, name: str) -> str:
        """Accept English ids or Persian names (پلو -> polo)."""
        name = str(name).strip()
        fa = {v: k for k, v in self.food_names_fa.items()}
        return fa.get(name, name)

    def yolo_names(self) -> dict[int, str]:
        """Stage-1 detector classes: foods first, then plates."""
        names = {i: f"food_{f}" for i, f in enumerate(self.foods)}
        names.update({self.n_foods + j: f"plate_{p}" for j, p in enumerate(self.plates)})
        return names

    def to_dict(self) -> dict:
        return {"foods": list(self.foods), "plates": list(self.plates), "food_names_fa": dict(self.food_names_fa)}


def class_space(cfg: dict) -> ClassSpace:
    c = cfg["classes"]
    return ClassSpace(tuple(c["foods"]), tuple(c["plates"]), dict(c.get("food_names_fa", {})))


def resolve_amp(setting, device_type: str = "cuda") -> bool:
    """amp: true/false/"auto". auto -> fp16 only on CUDA GPUs with tensor cores (compute capability >= 7.0).

    Pascal cards such as the GTX 1050 (sm_61) have crippled fp16 throughput: AMP is slower there."""
    if device_type != "cuda":
        return False
    if isinstance(setting, str) and setting.lower() == "auto":
        import torch
        return torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (7, 0)
    return bool(setting)
