import json
from pathlib import Path

TEMPLATES_DIR = Path("data/templates")


def is_ellipse(points, tol=0.02):
    xs = [p["x"] for p in points]
    ys = [p["y"] for p in points]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    rx, ry = (max(xs) - min(xs)) / 2, (max(ys) - min(ys)) / 2
    if rx == 0 or ry == 0:
        return None
    for p in points:
        v = ((p["x"] - cx) / rx) ** 2 + ((p["y"] - cy) / ry) ** 2
        if abs(v - 1.0) > tol:
            return None
    return cx, cy, rx, ry


def transform(node, counter):
    if node.get("type") == "VectorPolygon":
        pts = node.get("points", [])
        if len(pts) >= 8:
            res = is_ellipse(pts)
            if res:
                cx, cy, rx, ry = res
                counter[0] += 1
                return {
                    "type": "VectorEllipse",
                    "center": {"x": round(cx, 4), "y": round(cy, 4)},
                    "rx": round(rx, 4),
                    "ry": round(ry, 4),
                    "rotation": 0.0,
                }
    if "children" in node and isinstance(node["children"], list):
        node["children"] = [transform(c, counter) for c in node["children"]]
    return node


def dedup_last_point(node):
    """Убирает последнюю точку, если она совпадает с первой."""
    if node.get("type") == "VectorPolygon":
        pts = node.get("points", [])
        if len(pts) >= 2 and pts[0] == pts[-1]:
            node["points"] = pts[:-1]
    for c in node.get("children", []) or []:
        dedup_last_point(c)


for path in sorted(TEMPLATES_DIR.glob("*.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    counter = [0]
    data["params"] = transform(data["params"], counter)
    dedup_last_point(data["params"])
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{path.name}: {counter[0]} polygons -> ellipses")
