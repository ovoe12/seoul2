#!/usr/bin/env python3
"""
Build an administrative-dong flood-risk map for Seoul.

Core design:
- Observed Y: historical flood trace intensity from MOIS/ArcGIS flood polygons.
- Model: dependency-free ridge logistic regression implemented in Python.
- Output: CSV, model summary JSON, and a self-contained SVG choropleth HTML.

The script intentionally avoids geopandas/shapely/sklearn so it can run with the
bundled Python runtime in this workspace.
"""

from __future__ import annotations

import csv
import html
import json
import math
import statistics
import time
import urllib.parse
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

ADMIN_URL = (
    "https://raw.githubusercontent.com/southkorea/seoul-maps/master/"
    "kostat/2013/json/seoul_submunicipalities_geo_simple.json"
)
GU_URL = (
    "https://raw.githubusercontent.com/southkorea/seoul-maps/master/"
    "kostat/2013/json/seoul_municipalities_geo_simple.json"
)
FLOOD_QUERY_URL = (
    "https://portal.esrikr.com/arcgis/rest/services/Hosted/"
    "Flood_2002_2022/FeatureServer/0/query"
)
IMPERMEABLE_FILE_URL = (
    "https://datafile.seoul.go.kr/bigfile/iot/inf/nio_download.do?&useCache=false"
)
ELEVATION_URL = "https://api.opentopodata.org/v1/srtm90m"

ADMIN_PATH = DATA_DIR / "seoul_admin_dong_2013.geojson"
GU_PATH = DATA_DIR / "seoul_gu_2013.geojson"
FLOOD_PATH = DATA_DIR / "flood_2002_2022_seoul.geojson"
IMPERMEABLE_PATH = DATA_DIR / "impervious_gu_2020.csv"
ELEVATION_CACHE_PATH = DATA_DIR / "opentopodata_srtm90m_centroid_cache.json"

RESULT_CSV_PATH = ROOT / "seoul_flood_risk_results.csv"
MODEL_JSON_PATH = ROOT / "seoul_flood_risk_model_summary.json"
MAP_HTML_PATH = ROOT / "seoul_flood_risk_map.html"

LAT0 = 37.55
LON0 = 126.98
KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON = 111.320 * math.cos(math.radians(LAT0))

RISK_COLORS = {
    1: "#dbeafe",
    2: "#bbf7d0",
    3: "#fde68a",
    4: "#fb923c",
    5: "#dc2626",
}

# Simplified major stream centerlines used only as distance-to-water proxies.
# Coordinates are lon/lat, chosen to cover the Han River and major Seoul tributaries.
WATER_LINES = [
    [
        (126.75, 37.60),
        (126.80, 37.575),
        (126.86, 37.555),
        (126.91, 37.535),
        (126.96, 37.520),
        (127.02, 37.515),
        (127.08, 37.525),
        (127.14, 37.545),
        (127.18, 37.555),
    ],
    [(127.085, 37.70), (127.075, 37.64), (127.06, 37.59), (127.045, 37.535)],
    [(127.120, 37.445), (127.105, 37.470), (127.085, 37.490), (127.060, 37.515)],
    [(126.845, 37.475), (126.860, 37.500), (126.875, 37.525), (126.885, 37.555)],
    [(126.955, 37.565), (126.990, 37.570), (127.025, 37.565), (127.045, 37.550)],
]


def download(url: str, path: Path, *, post_data: dict[str, str] | None = None) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    encoded = urllib.parse.urlencode(post_data).encode("utf-8") if post_data else None
    request = urllib.request.Request(url, data=encoded, headers={"User-Agent": "codex-flood-risk/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        path.write_bytes(response.read())


def download_inputs() -> None:
    download(ADMIN_URL, ADMIN_PATH)
    download(GU_URL, GU_PATH)
    download(
        IMPERMEABLE_FILE_URL,
        IMPERMEABLE_PATH,
        post_data={"infId": "OA-22363", "seq": "1", "seqNo": "", "infSeq": "1"},
    )
    if FLOOD_PATH.exists() and FLOOD_PATH.stat().st_size > 0:
        return

    all_features = []
    offset = 0
    page_size = 2000
    while True:
        params = {
            "where": "stdg_ctpv_cd=11",
            "outFields": "objectid,fldn_grade,fldn_area,fldn_yr,fldn_dowa",
            "returnGeometry": "true",
            "outSR": "4326",
            "f": "geojson",
            "orderByFields": "objectid",
            "resultOffset": str(offset),
            "resultRecordCount": str(page_size),
        }
        query_url = FLOOD_QUERY_URL + "?" + urllib.parse.urlencode(params)
        with urllib.request.urlopen(query_url, timeout=90) as response:
            payload = json.loads(response.read().decode("utf-8"))
        features = payload.get("features", [])
        all_features.extend(features)
        if len(features) < page_size:
            break
        offset += len(features)
        time.sleep(0.2)

    FLOOD_PATH.write_text(
        json.dumps({"type": "FeatureCollection", "features": all_features}, ensure_ascii=False),
        encoding="utf-8",
    )


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def project(lon: float, lat: float) -> tuple[float, float]:
    return ((lon - LON0) * KM_PER_DEG_LON, (lat - LAT0) * KM_PER_DEG_LAT)


def unproject(x: float, y: float) -> tuple[float, float]:
    return (x / KM_PER_DEG_LON + LON0, y / KM_PER_DEG_LAT + LAT0)


def iter_rings(geom: dict) -> list[list[list[float]]]:
    if not geom:
        return []
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    if gtype == "Polygon":
        return coords
    if gtype == "MultiPolygon":
        rings = []
        for polygon in coords:
            rings.extend(polygon)
        return rings
    return []


def iter_polygons(geom: dict) -> list[list[list[list[float]]]]:
    if not geom:
        return []
    if geom.get("type") == "Polygon":
        return [geom.get("coordinates") or []]
    if geom.get("type") == "MultiPolygon":
        return geom.get("coordinates") or []
    return []


def ring_area_centroid_km(ring: list[list[float]]) -> tuple[float, float, float]:
    if len(ring) < 3:
        return 0.0, 0.0, 0.0
    pts = [project(float(lon), float(lat)) for lon, lat in ring]
    twice_area = 0.0
    cx = 0.0
    cy = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        cross = x1 * y2 - x2 * y1
        twice_area += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    if abs(twice_area) < 1e-12:
        avg_x = sum(x for x, _ in pts) / len(pts)
        avg_y = sum(y for _, y in pts) / len(pts)
        return 0.0, avg_x, avg_y
    area = twice_area / 2.0
    return area, cx / (3.0 * twice_area), cy / (3.0 * twice_area)


def geometry_area_centroid(geom: dict) -> tuple[float, tuple[float, float]]:
    total_area = 0.0
    weighted_x = 0.0
    weighted_y = 0.0
    fallback_points = []
    for polygon in iter_polygons(geom):
        if not polygon:
            continue
        outer_area, outer_x, outer_y = ring_area_centroid_km(polygon[0])
        polygon_area = abs(outer_area)
        polygon_x = outer_x
        polygon_y = outer_y
        for hole in polygon[1:]:
            hole_area, hole_x, hole_y = ring_area_centroid_km(hole)
            polygon_area -= abs(hole_area)
            polygon_x -= hole_x * abs(hole_area)
            polygon_y -= hole_y * abs(hole_area)
        if polygon_area > 0:
            total_area += polygon_area
            weighted_x += outer_x * polygon_area
            weighted_y += outer_y * polygon_area
        fallback_points.extend(polygon[0] if polygon else [])
    if total_area <= 0:
        if not fallback_points:
            return 0.0, (LON0, LAT0)
        lon = sum(float(p[0]) for p in fallback_points) / len(fallback_points)
        lat = sum(float(p[1]) for p in fallback_points) / len(fallback_points)
        return 0.0, (lon, lat)
    return total_area, unproject(weighted_x / total_area, weighted_y / total_area)


def geometry_bbox(geom: dict) -> tuple[float, float, float, float]:
    xs = []
    ys = []
    for ring in iter_rings(geom):
        for lon, lat in ring:
            xs.append(float(lon))
            ys.append(float(lat))
    if not xs:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(xs), min(ys), max(xs), max(ys))


def ring_contains(point: tuple[float, float], ring: list[list[float]]) -> bool:
    x, y = point
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = float(ring[i][0]), float(ring[i][1])
        xj, yj = float(ring[j][0]), float(ring[j][1])
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def geometry_contains(point: tuple[float, float], geom: dict) -> bool:
    for polygon in iter_polygons(geom):
        if not polygon:
            continue
        if not ring_contains(point, polygon[0]):
            continue
        if any(ring_contains(point, hole) for hole in polygon[1:]):
            continue
        return True
    return False


def point_segment_distance_km(
    point: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    px, py = project(point[0], point[1])
    ax, ay = project(a[0], a[1])
    bx, by = project(b[0], b[1])
    dx = bx - ax
    dy = by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    qx = ax + t * dx
    qy = ay + t * dy
    return math.hypot(px - qx, py - qy)


def distance_to_water_km(point: tuple[float, float]) -> float:
    distances = []
    for line in WATER_LINES:
        for a, b in zip(line, line[1:]):
            distances.append(point_segment_distance_km(point, a, b))
    return min(distances) if distances else 99.0


def parse_impervious_ratios(path: Path) -> dict[str, float]:
    raw = path.read_bytes()
    text = raw.decode("cp949")
    rows = list(csv.DictReader(text.splitlines()))
    result = {}
    for row in rows:
        gu = (row.get("자치구") or "").strip()
        value = (row.get("불투수면적 비율(퍼센트)") or "").strip()
        if not gu or not value:
            continue
        result[gu] = float(value) / 100.0
    return result


def fetch_elevations(points: list[tuple[str, float, float]]) -> dict[str, float | None]:
    if ELEVATION_CACHE_PATH.exists():
        cache = json.loads(ELEVATION_CACHE_PATH.read_text(encoding="utf-8"))
    else:
        cache = {}

    missing = [(code, lat, lon) for code, lat, lon in points if code not in cache]
    for start in range(0, len(missing), 100):
        chunk = missing[start : start + 100]
        if not chunk:
            continue
        locations = "|".join(f"{lat:.6f},{lon:.6f}" for _, lat, lon in chunk)
        url = ELEVATION_URL + "?" + urllib.parse.urlencode({"locations": locations})
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
        results = payload.get("results", [])
        for (code, _, _), item in zip(chunk, results):
            cache[code] = item.get("elevation")
        ELEVATION_CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        time.sleep(1.1)
    return cache


def minmax(values: list[float]) -> list[float]:
    lo = min(values)
    hi = max(values)
    if hi - lo < 1e-12:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return ordered[int(pos)]
    return ordered[lower] * (upper - pos) + ordered[upper] * (pos - lower)


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def fit_ridge_logistic(
    x_rows: list[list[float]],
    y: list[int],
    *,
    l2: float = 0.20,
    lr: float = 0.08,
    max_iter: int = 6000,
) -> tuple[list[float], list[float], list[float]]:
    n = len(x_rows)
    p = len(x_rows[0])
    means = [statistics.fmean(row[j] for row in x_rows) for j in range(p)]
    stds = []
    for j in range(p):
        variance = statistics.fmean((row[j] - means[j]) ** 2 for row in x_rows)
        stds.append(math.sqrt(variance) or 1.0)
    x = [[1.0] + [(row[j] - means[j]) / stds[j] for j in range(p)] for row in x_rows]
    beta = [0.0 for _ in range(p + 1)]

    positives = sum(y)
    negatives = n - positives
    pos_weight = n / (2 * positives) if positives else 1.0
    neg_weight = n / (2 * negatives) if negatives else 1.0
    weights = [pos_weight if label else neg_weight for label in y]

    for _ in range(max_iter):
        grad = [0.0 for _ in beta]
        for row, label, weight in zip(x, y, weights):
            pred = sigmoid(sum(b * v for b, v in zip(beta, row)))
            error = (pred - label) * weight
            for j, value in enumerate(row):
                grad[j] += error * value / n
        for j in range(1, len(beta)):
            grad[j] += l2 * beta[j] / n
        for j in range(len(beta)):
            beta[j] -= lr * grad[j]
    return beta, means, stds


def predict_ridge_logistic(row: list[float], beta: list[float], means: list[float], stds: list[float]) -> float:
    x = [1.0] + [(row[j] - means[j]) / stds[j] for j in range(len(row))]
    return sigmoid(sum(b * v for b, v in zip(beta, x)))


def auc_score(y_true: list[int], y_score: list[float]) -> float | None:
    pairs = sorted(zip(y_score, y_true), key=lambda item: item[0])
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return None
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def build_records() -> tuple[list[dict], dict]:
    admin = load_json(ADMIN_PATH)
    gu_geo = load_json(GU_PATH)
    floods = load_json(FLOOD_PATH)
    gu_name_by_code = {
        f["properties"]["code"]: f["properties"]["name"] for f in gu_geo.get("features", [])
    }
    impervious_by_gu = parse_impervious_ratios(IMPERMEABLE_PATH)
    fallback_impervious = statistics.fmean(impervious_by_gu.values()) if impervious_by_gu else 0.55

    records = []
    for feature in admin.get("features", []):
        props = feature["properties"]
        code = str(props["code"])
        gu_code = code[:5]
        gu_name = gu_name_by_code.get(gu_code, "")
        area_km2, centroid = geometry_area_centroid(feature["geometry"])
        bbox = geometry_bbox(feature["geometry"])
        records.append(
            {
                "code": code,
                "name": props.get("name", ""),
                "gu_code": gu_code,
                "gu_name": gu_name,
                "area_km2": area_km2,
                "centroid_lon": centroid[0],
                "centroid_lat": centroid[1],
                "bbox": bbox,
                "geometry": feature["geometry"],
                "flood_count": 0,
                "flood_area_m2": 0.0,
                "max_flood_grade": 0,
                "max_flood_year": None,
            }
        )

    for flood in floods.get("features", []):
        geom = flood.get("geometry")
        if not geom:
            continue
        _, centroid = geometry_area_centroid(geom)
        lon, lat = centroid
        matched = None
        for record in records:
            minx, miny, maxx, maxy = record["bbox"]
            if not (minx <= lon <= maxx and miny <= lat <= maxy):
                continue
            if geometry_contains((lon, lat), record["geometry"]):
                matched = record
                break
        if not matched:
            continue
        props = flood.get("properties") or {}
        matched["flood_count"] += 1
        matched["flood_area_m2"] += float(props.get("fldn_area") or 0)
        matched["max_flood_grade"] = max(matched["max_flood_grade"], int(props.get("fldn_grade") or 0))
        year = props.get("fldn_yr")
        if year:
            matched["max_flood_year"] = max(matched["max_flood_year"] or int(year), int(year))

    elevation_points = [(r["code"], r["centroid_lat"], r["centroid_lon"]) for r in records]
    elevations = fetch_elevations(elevation_points)

    for record in records:
        elevation = elevations.get(record["code"])
        if elevation is None:
            elevation = 40.0
        water_dist = distance_to_water_km((record["centroid_lon"], record["centroid_lat"]))
        impervious = impervious_by_gu.get(record["gu_name"], fallback_impervious)
        area = max(record["area_km2"], 0.05)
        lowland_score = max(0.0, min(1.0, (70.0 - float(elevation)) / 70.0))
        gradient_to_water = abs(float(elevation) - 15.0) / max(water_dist, 0.4)
        flatness_score = 1.0 / (1.0 + gradient_to_water / 20.0)
        record.update(
            {
                "elevation_m": float(elevation),
                "distance_to_major_water_km": water_dist,
                "lowland_score": lowland_score,
                "flatness_score": flatness_score,
                "impervious_ratio": impervious,
                "building_density_proxy": impervious / math.sqrt(area),
                "runoff_load_proxy": impervious * lowland_score * (1.0 / (1.0 + water_dist)),
            }
        )

    count_norm = minmax([math.log1p(r["flood_count"]) for r in records])
    area_norm = minmax(
        [
            math.log1p(r["flood_area_m2"] / max(r["area_km2"] * 1_000_000.0, 1.0) * 1000.0)
            for r in records
        ]
    )
    for idx, record in enumerate(records):
        grade_norm = (record["max_flood_grade"] or 0) / 6.0
        recent_norm = 0.0
        if record["max_flood_year"]:
            recent_norm = max(0.0, min(1.0, (int(record["max_flood_year"]) - 2002) / 20.0))
        observed_score = (
            0.35 * count_norm[idx]
            + 0.25 * area_norm[idx]
            + 0.25 * grade_norm
            + 0.15 * recent_norm
        )
        record["observed_history_score"] = observed_score

    positive_threshold = quantile([r["observed_history_score"] for r in records], 0.70)
    for record in records:
        record["target_high_history"] = int(record["observed_history_score"] >= positive_threshold and record["flood_count"] > 0)

    meta = {
        "admin_count": len(records),
        "flood_feature_count": len(floods.get("features", [])),
        "positive_threshold": positive_threshold,
        "positive_count": sum(r["target_high_history"] for r in records),
        "source_note": (
            "Drainage/sewer density was not used because a temporally matched, "
            "administrative-dong public dataset was not available in this run."
        ),
    }
    return records, meta


def train_and_score(records: list[dict], meta: dict) -> dict:
    feature_names = [
        "lowland_score",
        "flatness_score",
        "impervious_ratio",
        "building_density_proxy",
        "runoff_load_proxy",
        "distance_to_major_water_km",
    ]
    x_rows = [[float(record[name]) for name in feature_names] for record in records]
    y = [int(record["target_high_history"]) for record in records]

    beta, means, stds = fit_ridge_logistic(x_rows, y)
    probabilities = [predict_ridge_logistic(row, beta, means, stds) for row in x_rows]
    thresholds = [quantile(probabilities, q) for q in (0.20, 0.40, 0.60, 0.80)]

    for record, probability in zip(records, probabilities):
        grade = 1
        for threshold in thresholds:
            if probability > threshold:
                grade += 1
        record["predicted_probability"] = probability
        record["risk_grade"] = grade
        record["risk_color"] = RISK_COLORS[grade]

    brier = statistics.fmean((p - label) ** 2 for p, label in zip(probabilities, y))
    auc = auc_score(y, probabilities)
    coefficient_rows = []
    for idx, name in enumerate(["intercept"] + feature_names):
        coefficient_rows.append(
            {
                "feature": name,
                "coefficient": beta[idx],
                "odds_ratio": math.exp(beta[idx]) if abs(beta[idx]) < 20 else None,
            }
        )

    summary = {
        "algorithm": "Ridge logistic regression implemented in pure Python",
        "target": "Top 30% historical flood-trace intensity by administrative dong",
        "feature_names": feature_names,
        "coefficients": coefficient_rows,
        "risk_grade_thresholds": thresholds,
        "brier_score_in_sample": brier,
        "auc_in_sample": auc,
        "record_count": len(records),
        "positive_count": sum(y),
        "meta": meta,
        "sources": {
            "admin_boundaries": ADMIN_URL,
            "flood_trace_service": "https://portal.esrikr.com/arcgis/rest/services/Hosted/Flood_2002_2022/FeatureServer",
            "impervious_area": "https://data.seoul.go.kr/dataList/OA-22363/F/1/datasetView.do",
            "elevation": "https://www.opentopodata.org/",
        },
    }
    return summary


def write_csv(records: list[dict]) -> None:
    fields = [
        "code",
        "gu_name",
        "name",
        "area_km2",
        "centroid_lon",
        "centroid_lat",
        "flood_count",
        "flood_area_m2",
        "max_flood_grade",
        "max_flood_year",
        "observed_history_score",
        "elevation_m",
        "lowland_score",
        "flatness_score",
        "impervious_ratio",
        "building_density_proxy",
        "runoff_load_proxy",
        "distance_to_major_water_km",
        "target_high_history",
        "predicted_probability",
        "risk_grade",
    ]
    with RESULT_CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field) for field in fields})


def build_map_payload(records: list[dict], summary: dict) -> dict:
    features = []
    for record in records:
        props = {
            "code": record["code"],
            "gu_name": record["gu_name"],
            "name": record["name"],
            "area_km2": round(record["area_km2"], 3),
            "flood_count": record["flood_count"],
            "flood_area_m2": round(record["flood_area_m2"], 1),
            "max_flood_grade": record["max_flood_grade"],
            "max_flood_year": record["max_flood_year"],
            "observed_history_score": round(record["observed_history_score"], 4),
            "predicted_probability": round(record["predicted_probability"], 4),
            "risk_grade": record["risk_grade"],
            "risk_color": record["risk_color"],
            "elevation_m": round(record["elevation_m"], 1),
            "lowland_score": round(record["lowland_score"], 3),
            "flatness_score": round(record["flatness_score"], 3),
            "impervious_ratio": round(record["impervious_ratio"], 3),
            "building_density_proxy": round(record["building_density_proxy"], 3),
            "runoff_load_proxy": round(record["runoff_load_proxy"], 3),
            "distance_to_major_water_km": round(record["distance_to_major_water_km"], 3),
        }
        features.append({"type": "Feature", "properties": props, "geometry": record["geometry"]})

    top = sorted(records, key=lambda row: row["predicted_probability"], reverse=True)[:15]
    return {
        "type": "FeatureCollection",
        "features": features,
        "summary": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "record_count": len(records),
            "flood_feature_count": summary["meta"]["flood_feature_count"],
            "positive_count": summary["positive_count"],
            "auc": summary["auc_in_sample"],
            "brier": summary["brier_score_in_sample"],
            "algorithm": summary["algorithm"],
            "target": summary["target"],
            "top": [
                {
                    "name": f"{row['gu_name']} {row['name']}",
                    "probability": round(row["predicted_probability"], 4),
                    "grade": row["risk_grade"],
                    "flood_count": row["flood_count"],
                }
                for row in top
            ],
        },
    }


def write_html(records: list[dict], summary: dict) -> None:
    payload = build_map_payload(records, summary)
    map_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    top_rows = "\n".join(
        f"<tr><td>{idx}</td><td>{html.escape(item['name'])}</td>"
        f"<td>{item['probability']:.3f}</td><td>{item['grade']}</td>"
        f"<td>{item['flood_count']}</td></tr>"
        for idx, item in enumerate(payload["summary"]["top"], start=1)
    )
    auc = summary["auc_in_sample"]
    auc_text = "N/A" if auc is None else f"{auc:.3f}"
    brier_text = f"{summary['brier_score_in_sample']:.3f}"

    doc = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>서울시 행정동별 침수 예측 위험도 지도</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Noto Sans KR", "Malgun Gothic", Arial, sans-serif;
      color: #172033;
      background: #f5f7fb;
    }}
    .app {{
      min-height: 100vh;
      display: grid;
      grid-template-columns: minmax(0, 1fr) 390px;
    }}
    .map-wrap {{
      position: relative;
      min-height: 100vh;
      background: #e7eef7;
      overflow: hidden;
    }}
    svg {{
      width: 100%;
      height: 100vh;
      display: block;
    }}
    .dong {{
      stroke: #ffffff;
      stroke-width: 0.55;
      cursor: pointer;
      transition: opacity .15s, stroke-width .15s;
    }}
    .dong:hover, .dong.active {{
      stroke: #111827;
      stroke-width: 1.6;
      opacity: 0.95;
    }}
    .panel {{
      background: #ffffff;
      border-left: 1px solid #d8dee8;
      padding: 22px;
      overflow: auto;
      max-height: 100vh;
    }}
    h1 {{
      font-size: 24px;
      margin: 0 0 8px;
      line-height: 1.25;
    }}
    h2 {{
      font-size: 17px;
      margin: 24px 0 10px;
    }}
    p {{
      margin: 8px 0;
      line-height: 1.55;
    }}
    .muted {{
      color: #667085;
      font-size: 13px;
    }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      margin: 14px 0;
    }}
    .stat {{
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      padding: 10px;
      background: #f8fafc;
    }}
    .stat strong {{
      display: block;
      font-size: 20px;
      margin-top: 2px;
    }}
    .legend {{
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 6px;
      margin: 12px 0 16px;
    }}
    .legend span {{
      display: block;
      height: 24px;
      border-radius: 5px;
      border: 1px solid rgba(0,0,0,.13);
    }}
    .detail {{
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      padding: 14px;
      background: #f8fafc;
    }}
    .detail-title {{
      font-size: 19px;
      font-weight: 700;
      margin-bottom: 8px;
    }}
    .kv {{
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 6px 12px;
      font-size: 14px;
      border-top: 1px solid #e5e7eb;
      padding-top: 10px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      border-bottom: 1px solid #e5e7eb;
      padding: 7px 5px;
      text-align: left;
    }}
    th {{
      background: #f8fafc;
      font-weight: 700;
    }}
    .note {{
      border: 1px solid #fed7aa;
      background: #fff7ed;
      color: #7c2d12;
      padding: 12px;
      border-radius: 8px;
      font-size: 13px;
    }}
    .search {{
      width: 100%;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      padding: 10px 12px;
      margin: 12px 0;
      font-size: 14px;
    }}
    .tooltip {{
      position: absolute;
      pointer-events: none;
      background: rgba(17, 24, 39, .92);
      color: #fff;
      padding: 7px 9px;
      border-radius: 6px;
      font-size: 12px;
      transform: translate(12px, 12px);
      display: none;
      z-index: 10;
      white-space: nowrap;
    }}
    @media (max-width: 920px) {{
      .app {{
        grid-template-columns: 1fr;
      }}
      .panel {{
        border-left: 0;
        border-top: 1px solid #d8dee8;
        max-height: none;
      }}
      .map-wrap {{
        min-height: 58vh;
      }}
      svg {{
        height: 58vh;
      }}
    }}
  </style>
</head>
<body>
  <div class="app">
    <section class="map-wrap">
      <div class="tooltip" id="tooltip"></div>
      <svg id="map" viewBox="0 0 980 980" role="img" aria-label="서울시 행정동별 침수 예측 위험도 지도"></svg>
    </section>
    <aside class="panel">
      <h1>서울시 행정동별 침수 예측 위험도</h1>
      <p class="muted">Python으로 수집·전처리·모델링한 결과를 행정동 경계 SVG 지도로 표시했습니다.</p>
      <input class="search" id="search" placeholder="행정동 또는 자치구 검색">
      <div class="legend">
        <span style="background:#dbeafe" title="1등급"></span>
        <span style="background:#bbf7d0" title="2등급"></span>
        <span style="background:#fde68a" title="3등급"></span>
        <span style="background:#fb923c" title="4등급"></span>
        <span style="background:#dc2626" title="5등급"></span>
      </div>
      <p class="muted">1등급 낮음 → 5등급 높음. 등급은 예측확률의 5분위 기준입니다.</p>

      <div class="stats">
        <div class="stat">행정동<strong>{len(records)}</strong></div>
        <div class="stat">침수흔적<strong>{summary['meta']['flood_feature_count']:,}</strong></div>
        <div class="stat">AUC<strong>{auc_text}</strong></div>
        <div class="stat">Brier<strong>{brier_text}</strong></div>
      </div>

      <div class="detail" id="detail">
        <div class="detail-title">행정동을 선택하세요</div>
        <p class="muted">지도에서 지역을 클릭하면 예측확률, 침수 이력, 주요 입력 변수를 확인할 수 있습니다.</p>
      </div>

      <h2>상위 위험 행정동</h2>
      <table>
        <thead><tr><th>#</th><th>지역</th><th>예측확률</th><th>등급</th><th>침수건</th></tr></thead>
        <tbody>
          {top_rows}
        </tbody>
      </table>

      <h2>모형</h2>
      <p>
        알고리즘은 순수 Python으로 구현한 Ridge Logistic Regression입니다.
        종속변수는 행정안전부 침수흔적도에서 만든 행정동별 과거 침수강도 상위 30% 여부입니다.
      </p>
      <p class="note">
        하수구·배수시설 밀도는 과거 침수 이후 확충되는 역인과성 문제가 크고, 이번 실행에서 침수 발생 이전 시점의
        행정동 단위 공개자료를 확보하지 못해 모형 입력에서 제외했습니다. 지도는 정책 판단용 확정 자료가 아니라
        공개자료 기반 예측 시제품입니다.
      </p>
      <p class="muted">
        Sources: MOIS flood trace FeatureServer, southkorea/seoul-maps administrative boundaries,
        Seoul Open Data Plaza impervious-area CSV, OpenTopoData SRTM90m elevation.
      </p>
    </aside>
  </div>

  <script>
    const DATA = {map_json};
    const svg = document.getElementById('map');
    const tooltip = document.getElementById('tooltip');
    const detail = document.getElementById('detail');
    const search = document.getElementById('search');
    const W = 980;
    const H = 980;
    const PAD = 28;
    let active = null;

    function eachCoord(geom, cb) {{
      if (geom.type === 'Polygon') {{
        geom.coordinates.forEach(r => r.forEach(p => cb(p[0], p[1])));
      }} else if (geom.type === 'MultiPolygon') {{
        geom.coordinates.forEach(poly => poly.forEach(r => r.forEach(p => cb(p[0], p[1]))));
      }}
    }}

    let minLon = Infinity, minLat = Infinity, maxLon = -Infinity, maxLat = -Infinity;
    DATA.features.forEach(f => eachCoord(f.geometry, (lon, lat) => {{
      minLon = Math.min(minLon, lon);
      maxLon = Math.max(maxLon, lon);
      minLat = Math.min(minLat, lat);
      maxLat = Math.max(maxLat, lat);
    }}));

    function xy(lon, lat) {{
      const sx = (W - PAD * 2) / (maxLon - minLon);
      const sy = (H - PAD * 2) / (maxLat - minLat);
      const s = Math.min(sx, sy);
      const usedW = (maxLon - minLon) * s;
      const usedH = (maxLat - minLat) * s;
      const ox = (W - usedW) / 2;
      const oy = (H - usedH) / 2;
      return [ox + (lon - minLon) * s, oy + usedH - (lat - minLat) * s];
    }}

    function ringPath(ring) {{
      return ring.map((p, i) => {{
        const [x, y] = xy(p[0], p[1]);
        return `${{i === 0 ? 'M' : 'L'}}${{x.toFixed(2)}},${{y.toFixed(2)}}`;
      }}).join(' ') + ' Z';
    }}

    function geomPath(geom) {{
      if (geom.type === 'Polygon') return geom.coordinates.map(ringPath).join(' ');
      if (geom.type === 'MultiPolygon') return geom.coordinates.map(poly => poly.map(ringPath).join(' ')).join(' ');
      return '';
    }}

    function formatPct(value) {{
      return `${{(value * 100).toFixed(1)}}%`;
    }}

    function selectFeature(path, feature) {{
      if (active) active.classList.remove('active');
      active = path;
      active.classList.add('active');
      const p = feature.properties;
      detail.innerHTML = `
        <div class="detail-title">${{p.gu_name}} ${{p.name}}</div>
        <div class="kv">
          <span>위험등급</span><strong>${{p.risk_grade}}등급</strong>
          <span>예측확률</span><strong>${{formatPct(p.predicted_probability)}}</strong>
          <span>과거 침수흔적 건수</span><strong>${{p.flood_count}}</strong>
          <span>최대 침수등급</span><strong>${{p.max_flood_grade || '-'}}</strong>
          <span>최근 침수연도</span><strong>${{p.max_flood_year || '-'}}</strong>
          <span>고도(SRTM)</span><strong>${{p.elevation_m}} m</strong>
          <span>불투수면적 비율(구)</span><strong>${{formatPct(p.impervious_ratio)}}</strong>
          <span>주요 하천 거리</span><strong>${{p.distance_to_major_water_km}} km</strong>
          <span>저지대 점수</span><strong>${{p.lowland_score}}</strong>
          <span>완만지형 점수</span><strong>${{p.flatness_score}}</strong>
        </div>`;
    }}

    DATA.features.forEach(feature => {{
      const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
      path.setAttribute('d', geomPath(feature.geometry));
      path.setAttribute('fill', feature.properties.risk_color);
      path.setAttribute('class', 'dong');
      path.dataset.name = `${{feature.properties.gu_name}} ${{feature.properties.name}}`;
      path.addEventListener('mousemove', event => {{
        tooltip.style.display = 'block';
        tooltip.style.left = `${{event.clientX}}px`;
        tooltip.style.top = `${{event.clientY}}px`;
        tooltip.textContent = `${{path.dataset.name}} · ${{feature.properties.risk_grade}}등급 · ${{formatPct(feature.properties.predicted_probability)}}`;
      }});
      path.addEventListener('mouseleave', () => tooltip.style.display = 'none');
      path.addEventListener('click', () => selectFeature(path, feature));
      svg.appendChild(path);
    }});

    search.addEventListener('input', () => {{
      const q = search.value.trim().toLowerCase();
      document.querySelectorAll('.dong').forEach(path => {{
        const hit = !q || path.dataset.name.toLowerCase().includes(q);
        path.style.opacity = hit ? '1' : '.16';
      }});
    }});
  </script>
</body>
</html>
"""
    MAP_HTML_PATH.write_text(doc, encoding="utf-8")


def main() -> None:
    print("Downloading and loading public datasets...")
    download_inputs()
    print("Building administrative-dong records...")
    records, meta = build_records()
    print("Training ridge logistic regression...")
    summary = train_and_score(records, meta)
    print("Writing outputs...")
    write_csv(records)
    MODEL_JSON_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_html(records, summary)
    print(f"Done: {MAP_HTML_PATH.name}")
    print(f"Rows: {len(records)}, flood features: {summary['meta']['flood_feature_count']}")
    print(f"AUC: {summary['auc_in_sample']}, Brier: {summary['brier_score_in_sample']:.4f}")


if __name__ == "__main__":
    main()
