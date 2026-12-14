"""FastAPI viewer for the Prefect EO pipeline outputs, driven by the STAC catalogue.

Products are discovered through STAC: collection.json -> items -> assets -> files.
Gold-zone files that no item references are shown too, flagged "not in STAC"
(set SHOW_UNCATALOGUED=0 for STAC-only).

Data source
  * S3 mode (docker compose): STAC collection and item JSON are read from S3; displayable
    data files are mirrored into PROJECT_ROOT (raw_zone excluded) at startup and on page load.
  * Local mode: otherwise PROJECT_ROOT is read as is, with
        PROJECT_ROOT/datalake/gold_zone/...   PROJECT_ROOT/stac_catalog/collection.json

Run:  PROJECT_ROOT=/path/to/project uvicorn viewer:app --reload
"""
import hashlib
import io
import json
import os
import posixpath
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path, PurePosixPath

import geopandas as gpd
import numpy as np
import rasterio
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from rasterio.warp import Resampling, calculate_default_transform, reproject

ROOT = Path(os.getenv("PROJECT_ROOT", os.getenv("CATALOG_ROOT", "."))).resolve()
SHOW_UNCATALOGUED = os.getenv("SHOW_UNCATALOGUED", "1") != "0"  # on by default; set to 0 for STAC-only
STATIC = Path(__file__).parent / "static"


def _stac_dir() -> Path:
    if os.getenv("STAC_DIR"):
        return Path(os.environ["STAC_DIR"]).resolve()
    d = ROOT / "stac_catalog"
    if (d / "collection.json").exists():
        return d
    found = next(ROOT.rglob("collection.json"), None)  # e.g. a different prefix in the bucket
    return found.parent if found else d


def _gold_dir() -> Path:
    d = ROOT / "datalake" / "gold_zone"
    if d.exists():
        return d
    return next((p for p in ROOT.rglob("gold_zone") if p.is_dir()), d)


# ------------------------------------------------------------- S3 -> local cache
_sync_lock = threading.Lock()


def sync_from_s3() -> int | None:
    """Mirror the bucket into ROOT, keeping key paths (so the STAC '../../datalake' hrefs resolve).
    Returns the number of files downloaded, or None when S3 is not configured (local mode)."""
    endpoint = os.getenv("S3_ENDPOINT_URL")
    if not endpoint:
        return None
    import boto3  # already part of the pipeline environment

    s3 = boto3.client(
        "s3", endpoint_url=endpoint, region_name=os.getenv("S3_REGION", "us-east-1"),
        aws_access_key_id=os.environ["S3_ACCESS_KEY"], aws_secret_access_key=os.environ["S3_SECRET_KEY"],
    )
    bucket, prefix = os.environ["S3_BUCKET"], os.getenv("S3_PREFIX", "").strip("/")
    downloaded = 0
    with _sync_lock:
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                rel = key[len(prefix):].lstrip("/") if prefix else key
                if not rel or key.endswith("/") or "raw_zone/" in rel:  # raw inputs are never drawn (embeddings are large)
                    continue
                dest = (ROOT / rel).resolve()
                if ROOT not in dest.parents:  # never write outside the cache
                    continue
                ts = obj["LastModified"].timestamp()
                if dest.exists() and dest.stat().st_size == obj["Size"] and abs(dest.stat().st_mtime - ts) < 2:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, key, str(dest))
                os.utime(dest, (ts, ts))
                downloaded += 1
    return downloaded


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        n = sync_from_s3()
        print(f"[viewer] S3 sync: {'local mode' if n is None else f'{n} file(s) downloaded'}")
    except Exception as e:  # keep serving whatever is in the cache
        print(f"[viewer] initial S3 sync failed: {e}")
    yield


# Class codes used by the pipeline (paved_classes / unpaved_classes tags in the GeoTIFF)
PAVED, UNPAVED = "0", "1"
LABELS = {PAVED: "paved", UNPAVED: "unpaved", "uncertain": "uncertain"}
# The per-road shapefile has ~58 OSM columns, mostly empty. Send only the useful ones.
ROAD_COLUMNS = ["id", "name", "highway", "surface", "inference", "confidence", "n_pixels"]

app = FastAPI(title="EO pipeline viewer", lifespan=lifespan)


@app.post("/api/refresh")
def refresh():
    """Pull new/changed files from S3 (no-op in local mode). Called by the page on load."""
    try:
        n = sync_from_s3()
    except Exception as e:
        raise HTTPException(502, f"S3 sync failed: {e}")
    return {"mode": "local" if n is None else "s3", "downloaded": n or 0}


# ---------------------------------------------------------------- STAC access
def _s3_client():
    """S3-compatible client configured like the pipeline's shared client."""
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.getenv("S3_REGION", "us-east-1"),
        aws_access_key_id=os.environ["S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["S3_SECRET_KEY"],
        config=Config(s3={"addressing_style": "path"}),
    )


def _bucket_key(key: str) -> str:
    """Apply S3_PREFIX once, matching the paths used by sync_from_s3()."""
    prefix = os.getenv("S3_PREFIX", "").strip("/")
    key = key.lstrip("/")
    return key if not prefix or key == prefix or key.startswith(prefix + "/") else f"{prefix}/{key}"


def _cached_folder_for_key(key: str) -> Path:
    """Map an S3 key back to its corresponding folder under ROOT."""
    prefix = os.getenv("S3_PREFIX", "").strip("/")
    relative = key[len(prefix):].lstrip("/") if prefix and key.startswith(prefix + "/") else key
    return ROOT.joinpath(*PurePosixPath(relative).parent.parts).resolve()


def _items_from_s3() -> list[tuple[dict, Path]]:
    """Read collection and item JSON from the same S3 keys used by the pipeline."""
    catalog_bucket = os.environ["S3_BUCKET"]
    collection_key = _bucket_key(os.getenv("STAC_COLLECTION", "stac_catalog/collection.json"))
    s3 = _s3_client()

    def read_json(bucket: str, key: str) -> dict:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        return json.loads(body.decode("utf-8"))

    collection = read_json(catalog_bucket, collection_key)
    out = []
    for link in collection.get("links", []):
        if link.get("rel") != "item" or not link.get("href"):
            continue
        href = link["href"]
        if href.startswith("s3://"):
            item_bucket, item_key = href[5:].split("/", 1)
        else:
            item_bucket = catalog_bucket
            item_key = _bucket_key(posixpath.normpath(
                posixpath.join(posixpath.dirname(collection_key), href)
            ))
        item = read_json(item_bucket, item_key)
        out.append((item, _cached_folder_for_key(item_key)))
    return out


def _items() -> list[tuple[dict, Path]]:
    """All items linked from collection.json, with each item's local asset folder."""
    if os.getenv("STAC_DIR"):
        stac_dir = Path(os.environ["STAC_DIR"]).resolve()
        coll_path = stac_dir / "collection.json"
        if not coll_path.exists():
            return []
        out = []
        for link in json.loads(coll_path.read_text()).get("links", []):
            if link.get("rel") != "item":
                continue
            item_path = (stac_dir / link["href"]).resolve()
            if item_path.exists():
                out.append((json.loads(item_path.read_text()), item_path.parent))
        return out

    if os.getenv("S3_ENDPOINT_URL"):
        return _items_from_s3()

    stac_dir = _stac_dir()
    coll_path = stac_dir / "collection.json"
    if not coll_path.exists():
        return []
    out = []
    for link in json.loads(coll_path.read_text()).get("links", []):
        if link.get("rel") != "item":
            continue
        item_path = (stac_dir / link["href"]).resolve()
        if item_path.exists():
            out.append((json.loads(item_path.read_text()), item_path.parent))
    return out


def _asset_path(item_id: str, key: str) -> Path:
    for item, folder in _items():
        if item["id"] == item_id and key in item.get("assets", {}):
            p = (folder / item["assets"][key]["href"]).resolve()
            if ROOT in p.parents and p.exists():  # stay inside the project folder
                return p
    raise HTTPException(404, f"Asset '{key}' of item '{item_id}' not found")


@lru_cache(maxsize=64)
def _checksum_ok(path: str, mtime: float, expected: str) -> bool:
    """Compare against the STAC file:checksum (multihash, 1220 = sha-256)."""
    return ("1220" + hashlib.sha256(Path(path).read_bytes()).hexdigest()) == expected


@app.get("/api/items")
def items():
    """STAC item footprints."""
    features = []
    for item, _ in _items():
        geom = item.get("geometry")
        if geom is None and item.get("bbox"):
            w, s, e, n = item["bbox"][:4]
            geom = {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}
        if geom:
            props = {"id": item["id"], **{k: v for k, v in item.get("properties", {}).items()
                                           if isinstance(v, (str, int, float))}}
            features.append({"type": "Feature", "geometry": geom, "properties": props})
    return {"type": "FeatureCollection", "features": features}


@app.get("/api/products")
def products():
    """Displayable layers: data assets of STAC items, plus gold-zone files no item references."""
    out, known = [], set()
    for item, folder in _items():
        for key, a in item.get("assets", {}).items():
            p = (folder / a["href"]).resolve()
            known.add(p)
            href, roles = a["href"].lower(), a.get("roles", [])
            if "source" in roles or not p.exists():
                continue  # raw inputs are not drawn
            kind = "vector" if href.endswith(".shp") else "raster" if href.endswith((".tif", ".tiff")) else None
            if kind is None:
                continue  # sidecar files (.dbf, .shx, ...)
            verified = _checksum_ok(str(p), p.stat().st_mtime, a["file:checksum"]) if "file:checksum" in a else None
            base = f"/api/{'layers' if kind == 'vector' else 'raster'}/{item['id']}/{key}"
            out.append({"kind": kind, "name": p.stem, "title": a.get("title", key), "item": item["id"],
                        "catalogued": True, "verified": verified, "url": base})
    gold = _gold_dir()
    for shp in sorted(gold.glob("*.shp")) if SHOW_UNCATALOGUED and gold.exists() else []:
        if shp.resolve() not in known:
            out.append({"kind": "vector", "name": shp.stem, "title": shp.stem, "item": None,
                        "catalogued": False, "verified": None, "url": f"/api/layers/uncatalogued/{shp.stem}"})
    return out


# ------------------------------------------------------------------- vectors
@app.get("/api/layers/{item_id}/{asset_key}")
def layer(item_id: str, asset_key: str, max_features: int = Query(20000, le=100000)):
    if item_id == "uncatalogued":  # lookup by name, never by path
        if not SHOW_UNCATALOGUED:
            raise HTTPException(404, "Uncatalogued layers are disabled")
        path = {p.stem: p for p in _gold_dir().glob("*.shp")}.get(asset_key)
        if path is None:
            raise HTTPException(404, f"Layer '{asset_key}' not found")
    else:
        path = _asset_path(item_id, asset_key)

    gdf = gpd.read_file(path)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)  # the road layer is stored in EPSG:32634
    gdf = gdf.iloc[:max_features]

    if path.stem.startswith("per_road_inference"):
        gdf = gdf[[c for c in ROAD_COLUMNS if c in gdf.columns] + ["geometry"]].copy()
        gdf["surface_class"] = gdf["inference"].astype(str).map(LABELS).fillna("uncertain")
        gdf = gdf.sort_values("confidence", ascending=True)  # confident roads drawn last (on top)
    if not gdf.geom_type.isin(["Point", "MultiPoint"]).all():
        gdf["geometry"] = gdf.geometry.simplify(1e-5)  # ~1 m
    return json.loads(gdf.to_json(drop_id=True))


# -------------------------------------------------------------------- raster
@lru_cache(maxsize=8)
def _render_raster(path: str, mtime: float):
    """Band 1 (predicted class) -> WGS84 RGBA PNG + bounds. Cached per file version."""
    with rasterio.open(path) as src:
        dst_crs = "EPSG:4326"
        transform, w, h = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds)
        cls = np.zeros((h, w), dtype=np.float32)
        reproject(rasterio.band(src, 1), cls, src_transform=src.transform, src_crs=src.crs, src_nodata=0,
                  dst_transform=transform, dst_crs=dst_crs, dst_nodata=0, resampling=Resampling.nearest)
        west, north = transform * (0, 0)
        east, south = transform * (w, h)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[cls == 1] = (42, 111, 219, 190)   # raster value 1 = class 0 = paved
    rgba[cls == 2] = (217, 130, 43, 190)   # raster value 2 = class 1 = unpaved
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    return buf.getvalue(), [[south, west], [north, east]]


@app.get("/api/raster/{item_id}/{asset_key}/info")
def raster_info(item_id: str, asset_key: str):
    p = _asset_path(item_id, asset_key)
    return {"bounds": _render_raster(str(p), p.stat().st_mtime)[1]}


@app.get("/api/raster/{item_id}/{asset_key}/png")
def raster_png(item_id: str, asset_key: str):
    p = _asset_path(item_id, asset_key)
    return Response(_render_raster(str(p), p.stat().st_mtime)[0], media_type="image/png")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")