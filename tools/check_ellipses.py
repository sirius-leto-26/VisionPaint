import json, math
from pathlib import Path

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

for path in sorted(Path("data/templates").glob("*.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    def walk(node):
        if node.get("type") == "VectorPolygon":
            pts = node.get("points", [])
            if len(pts) >= 8:
                res = is_ellipse(pts)
                if res:
                    print(path.name, "эллипс:", res, f"({len(pts)} точек)")
        for c in node.get("children", []) or []:
            walk(c)
    walk(data["params"])