"""Stage-level disk cache so successful pipeline outputs are never re-paid."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

TModel = TypeVar("TModel", bound=BaseModel)


def _repo_cache_key(repo_source: str, base_commit: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", Path(repo_source).name or repo_source).strip("-") or "repo"
    digest = hashlib.sha1(f"{repo_source}@{base_commit}".encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{base_commit[:10]}_{digest}"


class StageCache:
    """Persists and reloads validated Pydantic outputs for every pipeline stage."""

    def __init__(self, cache_root: Path, repo_source: str, base_commit: str) -> None:
        self.cache_dir = (cache_root / _repo_cache_key(repo_source, base_commit)).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, stage_key: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", stage_key)
        return self.cache_dir / f"{safe}.json"

    def exists(self, stage_key: str) -> bool:
        return self.path_for(stage_key).is_file()

    def load(self, stage_key: str, model_cls: type[TModel]) -> TModel | None:
        p = self.path_for(stage_key)
        if not p.is_file():
            return None
        return model_cls.model_validate_json(p.read_text(encoding="utf-8"))

    def save(self, stage_key: str, model_obj: BaseModel) -> Path:
        p = self.path_for(stage_key)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(model_obj.model_dump_json(indent=2) + "\n")
        return p

    def load_list(self, stage_key: str, item_cls: type[TModel]) -> list[TModel] | None:
        p = self.path_for(stage_key)
        if not p.is_file():
            return None
        raw = json.loads(p.read_text(encoding="utf-8"))
        return [item_cls.model_validate(item) for item in raw]

    def save_list(self, stage_key: str, items: list[BaseModel]) -> Path:
        p = self.path_for(stage_key)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = [item.model_dump(mode="json") for item in items]
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
        return p

    def seed_from_report_dir(self, report_dir: Path) -> list[str]:
        """Copy valid stage artifacts from an existing report directory into the cache."""
        seeded: list[str] = []
        mapping = {
            "repo_index.json": "01_repo_index",
            "repo_blueprint.json": "02_repo_blueprint",
            "planning_result.json": "04_planning_result",
        }
        for src_name, cache_key in mapping.items():
            src = report_dir / src_name
            if src.is_file():
                dest = self.path_for(cache_key)
                dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                seeded.append(cache_key)
        return seeded

    def status_summary(self) -> dict[str, bool]:
        """Report which standard stages are already cached."""
        keys = ("01_repo_index", "02_repo_blueprint", "03_candidates", "04_planning_result")
        return {k: self.exists(k) for k in keys}
