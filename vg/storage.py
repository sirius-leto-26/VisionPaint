import json
from pathlib import Path
from typing import Any, Dict, List, Optional, TypeVar, Union

from .vpoint import VectorPoint
from .vline import VectorLine
from .vbezier import VectorCubicBezier
from .vpolygon import VectorPolygon
from .vellipse import VectorEllipse
from .vgroup import VectorGroup

T = TypeVar("T")

# map: python class <-> JSON "type" field
_TYPE_MAP = {
    "VectorLine": VectorLine,
    "VectorCubicBezier": VectorCubicBezier,
    "VectorPolygon": VectorPolygon,
    "VectorEllipse": VectorEllipse,
    "VectorGroup": VectorGroup,
}


def _point_to_dict(p: VectorPoint) -> Dict[str, float]:
    d = {"x": float(p.x), "y": float(p.y)}
    # save extra VectorPoint attributes, if any
    for k, v in getattr(p, "__dict__", {}).items():
        if k not in {"x", "y", "_pt_cache"} and not k.startswith("_"):
            d[k] = v
    return d


def _point_from_dict(d: Dict[str, Any]) -> VectorPoint:
    """Supporting {"x":..., "y":...} or [x, y]"""
    if isinstance(d, dict):
        return VectorPoint(float(d["x"]), float(d["y"]))
    if isinstance(d, (list, tuple)) and len(d) >= 2:
        return VectorPoint(float(d[0]), float(d[1]))
    raise ValueError(f"Invalid point format: {d!r}")


def _params_to_dict(obj: Any) -> Dict[str, Any]:
    """Convert params to dict"""
    if isinstance(obj, VectorLine):
        return {"type": "VectorLine", "points": [_point_to_dict(p) for p in obj.points]}
    if isinstance(obj, VectorCubicBezier):
        return {
            "type": "VectorCubicBezier",
            "p0": _point_to_dict(obj.p0),
            "p1": _point_to_dict(obj.p1),
            "p2": _point_to_dict(obj.p2),
            "p3": _point_to_dict(obj.p3),
        }
    if isinstance(obj, VectorPolygon):
        return {"type": "VectorPolygon", "points": [_point_to_dict(p) for p in obj.points]}
    if isinstance(obj, VectorEllipse):
        return {
            "type": "VectorEllipse",
            "center": _point_to_dict(obj.center),
            "rx": float(obj.rx),
            "ry": float(obj.ry),
            "rotation": float(obj.rotation),
        }
    if isinstance(obj, VectorGroup):
        return {
            "type": "VectorGroup",
            "children": [_params_to_dict(c) for c in obj.children],
        }
    raise TypeError(f"Unsupported vector type: {type(obj)}")


def _params_from_dict(d: Dict[str, Any]) -> Any:
    """Convert dict to params"""
    if d is None:
        raise ValueError("Null node in JSON")

    if isinstance(d, dict) and len(d) == 1:
        k, v = next(iter(d.items()))
        if k in _TYPE_MAP:
            node = {"type": k}
            if isinstance(v, dict):
                node.update(v)
            return _params_from_dict(node)

    t = d.get("type")
    if t is None:
        if "params" in d and isinstance(d["params"], dict) and "type" in d["params"]:
            return _params_from_dict(d["params"])
        raise ValueError("Missing 'type' in JSON node")

    p = d.get("params", d)

    if t == "VectorLine":
        return VectorLine(points=[_point_from_dict(pt) for pt in p["points"]])
    if t == "VectorCubicBezier":
        return VectorCubicBezier(
            p0=_point_from_dict(p["p0"]),
            p1=_point_from_dict(p["p1"]),
            p2=_point_from_dict(p["p2"]),
            p3=_point_from_dict(p["p3"]),
        )
    if t == "VectorPolygon":
        return VectorPolygon(points=[_point_from_dict(pt) for pt in p["points"]])
    if t == "VectorEllipse":
        return VectorEllipse(
            center=_point_from_dict(p["center"]),
            rx=float(p["rx"]),
            ry=float(p["ry"]),
            rotation=float(p.get("rotation", 0.0)),
        )
    if t == "VectorGroup":
        children = p.get("children", [])
        return VectorGroup(children=[_params_from_dict(c) for c in children])
    raise ValueError(f"Unknown vector type in JSON: {t}")


def save(obj: Any, path: Union[str, Path], styles_path: Optional[Union[str, Path]] = None) -> None:
    data = {"params": _params_to_dict(obj)}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    if styles_path is not None:
        # Collect styles based on children indexes 
        def collect_styles(o: Any) -> List[Any]:
            if isinstance(o, VectorGroup):
                items = []
                for c in o.children:
                    items.extend(collect_styles(c))
                return items
            st = getattr(o, "style", None)
            if st is None:
                return []
            return [dict(st)]

        styles = collect_styles(obj)
        sp = Path(styles_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        with sp.open("w", encoding="utf-8") as f:
            json.dump(styles, f, ensure_ascii=False, indent=2)


def load(path: Union[str, Path], styles_path: Optional[Union[str, Path]] = None) -> Any:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    # Root: support {"example": {...}} and {"params": ...}
    if "example" in raw and isinstance(raw["example"], dict):
        ex = raw["example"]
        if "type" in ex:
            obj = _params_from_dict(ex)
        elif "params" in ex:
            obj = _params_from_dict(ex["params"])
        else:
            raise ValueError("Invalid 'example' node: missing 'type' or 'params'")
    elif "params" in raw:
        obj = _params_from_dict(raw["params"])
    else:
        obj = _params_from_dict(raw)

    if styles_path is not None:
        sp = Path(styles_path)
        with sp.open("r", encoding="utf-8") as f:
            styles = json.load(f)

        def _apply_styles_ordered(o: Any, it, key=None) -> None:
            if isinstance(o, VectorGroup):
                children = sorted(o.children, key=key) if key else list(o.children)
                for c in children:
                    _apply_styles_ordered(c, it, key)
            else:
                st = next(it, None)
                if st is not None:
                    setattr(o, "style", st)

        _apply_styles_ordered(obj, iter(styles))

    return obj


def find_by_type(objs: List[Any], type_name: str) -> List[Any]:
    # Accept "line"/"cubic"/... and "VectorLine"/"VectorCubicBezier"/...
    mapping = {
        "line": VectorLine,
        "cubic": VectorCubicBezier,
        "polygon": VectorPolygon,
        "ellipse": VectorEllipse,
        "group": VectorGroup,
        "vectorline": VectorLine,
        "vectorcubicbezier": VectorCubicBezier,
        "vectorpolygon": VectorPolygon,
        "vectorellipse": VectorEllipse,
        "vectorgroup": VectorGroup,
    }
    cls = mapping.get(type_name.lower())
    if cls is None:
        return []
    return [o for o in objs if isinstance(o, cls)]


def to_dict(obj: Any) -> Dict[str, Any]:
    return {"params": _params_to_dict(obj)}


def from_dict(d: Dict[str, Any]) -> Any:
    return _params_from_dict(d.get("params", d))