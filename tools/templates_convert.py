#!/usr/bin/env python3
"""Конвертер legacy app/templates.py -> data/templates/*.json (vg.storage).

Подготовка:
    cp app/templates.py app/templates_legacy.py

Запуск:
    python tools/convert_templates.py

Результат:
    data/templates/00_circle.json, 01_square.json, ... — по файлу на шаблон.
    Префикс 00, 01, ... сохраняет порядок SIMPLE -> COMPOSITE -> OUTLINES,
    чтобы сортировка `sorted(glob("*.json"))` в загрузчике не перемешала задания.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY_PATH = ROOT / "app" / "old_templates.py"
OUT_DIR = ROOT / "data" / "templates"


class _LegacyTemplate:
    def __init__(self, identifier, name, difficulty, paths, closed):
        self.identifier = identifier
        self.name = name
        self.difficulty = difficulty
        self.paths = paths
        self.closed = closed


def _load_legacy():
    """Импортирует legacy-модуль, подменив vg.MaskTemplate заглушкой."""
    fake_vg = types.ModuleType("vg")
    fake_vg.MaskTemplate = _LegacyTemplate
    sys.modules["vg"] = fake_vg

    spec = importlib.util.spec_from_file_location("legacy_templates", LEGACY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pt(x: float, y: float) -> dict:
    return {"x": round(float(x), 6), "y": round(float(y), 6)}


def _path_to_node(pts) -> dict:
    cleaned = [(round(float(x), 6), round(float(y), 6)) for x, y in pts]
    if len(cleaned) >= 3:
        return {
            "type": "VectorPolygon",
            "points": [_pt(x, y) for x, y in cleaned],
        }
    return {
        "type": "VectorLine",
        "points": [_pt(x, y) for x, y in cleaned],
    }


def _template_to_json(tpl) -> dict:
    children = [_path_to_node(p) for p in tpl.paths]
    return {
        "identifier": tpl.identifier,
        "name": tpl.name,
        "difficulty": int(tpl.difficulty),
        "params": {
            "type": "VectorGroup",
            "children": children,
        },
    }


def main() -> None:
    if not LEGACY_PATH.is_file():
        raise SystemExit(
            f"Не найден {LEGACY_PATH}.\n"
            f"Скопируйте туда старый app/templates.py как app/templates_legacy.py."
        )

    module = _load_legacy()
    templates = list(getattr(module, "TEMPLATES", []))
    if not templates:
        raise SystemExit("В legacy-модуле нет TEMPLATES")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for index, tpl in enumerate(templates):
        data = _template_to_json(tpl)
        filename = f"{index:02d}_{data['identifier']}.json"
        out_path = OUT_DIR / filename
        out_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            f"  {filename:<22} "
            f"{data['name']:<14} "
            f"difficulty={data['difficulty']}  "
            f"children={len(data['params']['children'])}"
        )

    print(f"\nГотово: {len(templates)} файлов в {OUT_DIR}")


if __name__ == "__main__":
    main()
