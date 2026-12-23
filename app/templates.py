from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from vg import MaskTemplate, from_dict

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "data" / "templates"


def _load_one(path: Path) -> Optional[MaskTemplate]:
    """Загрузить один JSON-шаблон.

    Поддерживаемые форматы:
      A) {"identifier","name","difficulty", "example": <vg-node>}
      B) {"identifier","name","difficulty", "params":  <vg-node>}
      C) {"identifier","name","difficulty", "type": "<Vector*>", ...<поля vg>}
      D) <vg-node> в корне — identifier/name берутся из имени файла
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None

    identifier = raw.get("identifier") or path.stem
    name = raw.get("name") or identifier
    difficulty = int(raw.get("difficulty", 1))

    if isinstance(raw.get("example"), dict):
        node = raw["example"]
    elif isinstance(raw.get("params"), dict):
        node = raw["params"]
    elif "type" in raw:
        # корень сам является vg-нодой, отфильтровываем метаданные
        node = {k: v for k, v in raw.items()
                if k not in {"identifier", "name", "difficulty"}}
    else:
        return None

    try:
        shape = from_dict(node)
    except Exception:
        return None

    return MaskTemplate(
        identifier=identifier,
        name=name,
        difficulty=difficulty,
        shapes=(shape,),
    )


def _load_all(directory: Path) -> List[MaskTemplate]:
    if not directory.is_dir():
        return []
    items: List[MaskTemplate] = []
    for path in sorted(directory.glob("*.json")):
        tpl = _load_one(path)
        if tpl is not None:
            items.append(tpl)
    return items


TEMPLATES: List[MaskTemplate] = _load_all(TEMPLATES_DIR)