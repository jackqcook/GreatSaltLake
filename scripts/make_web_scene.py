"""Data for the interactive lake-level explorer (web/gsl_explorer/scene.json).

Everything shown on the page comes from files the model already produced:
  terrain   USGS topobathymetric lakebed model (20 m, data/interim/terrain_20m.npy) inside
            the lake basin; HRRR's 3 km model terrain (SHGT in the ARL files) outside it,
            with fractal detail added to the mountains for looks only
  lakebed   north arm / south system labels (arms_20m.npy), so only the lake floods
  results   web_level_sweep.py: central model, HYSPLIT transport, 2022 weather, every
            0.25 ft of constant lake level
  winds     HRRR 10 m and 800 hPa winds for two 2022 storms (ARL files), rotated from
            HRRR grid-relative to earth-relative
Arrays are little-endian, gzipped and base64-encoded."""
import base64
import gzip
import json

import numpy as np
import pandas as pd
from pyproj import Transformer
from rasterio.warp import Resampling, reproject
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import box, mapping
from shapely.ops import unary_union

from gsl_dust import arl, boundaries, decisions, hysplit_run, surface_survey
from gsl_dust.config import CELL_M, CRS, DATA_INTERIM, ROOT
from gsl_dust.datums import ngvd29_ft_to_navd88_ft
from gsl_dust.grid import LATTICE

OUT = ROOT / "web" / "gsl_explorer" / "scene.json"
# Scene: 190 km square in UTM 12N around the lake, the Salt Lake Valley and the Wasatch
X0, X1, Y0, Y1 = 290_000.0, 480_000.0, 4_455_000.0, 4_645_000.0
N = 1024
PX = (X1 - X0) / N
WIND_N = 64
HRRR_PROJ = "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 +a=6371229 +b=6371229 +units=m +no_defs"
STORM_FILES = {"apr5": None, "may3": ["20220502", "20220503"], "may20": ["20220519", "20220520"]}  # None: no ARL file kept
WIND_LEVELS = {"sfc": (0, "U10M", "V10M"), "up": (6, "UWND", "VWND")}  # level 6 = 800 hPa


def enc(a, dtype):
    a = np.ascontiguousarray(np.asarray(a).astype(dtype))
    return {"dtype": np.dtype(dtype).name, "shape": list(a.shape),
            "b64": base64.b64encode(gzip.compress(a.astype(a.dtype.newbyteorder("<")).tobytes(), 9)).decode()}


def arl_records(path):
    """{(time, level, var): field} plus the grid definition from the index record."""
    raw = open(path, "rb").read()
    idx = raw[arl.HEADER_LEN:arl.HEADER_LEN + 108].decode()
    f7 = lambda i: float(idx[9 + 7 * i:16 + 7 * i])
    grid = {"size_km": f7(4), "sync_x": f7(7), "sync_y": f7(8), "sync_lat": f7(9), "sync_lon": f7(10),
            "nx": int(idx[93:96]), "ny": int(idx[96:99])}
    out = {}
    for info, f in arl.read_file(path):
        t = pd.Timestamp(year=2000 + info["yy"], month=info["mm"], day=info["dd"], hour=info["hh"], tz="UTC")
        out[(t, info["level"], info["var"])] = f
    return out, grid


def scene_xy():
    c = X0 + (np.arange(N) + 0.5) * PX
    r = Y1 - (np.arange(N) + 0.5) * PX
    return np.meshgrid(c, r)


def hrrr_index(grid, xs, ys):
    """Fractional 0-based (row from south, col from west) of UTM points on the ARL grid."""
    to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    to_lcc = Transformer.from_crs("EPSG:4326", HRRR_PROJ, always_xy=True)
    lon, lat = to_ll.transform(xs, ys)
    sx, sy = to_lcc.transform(grid["sync_lon"] - 360.0, grid["sync_lat"])
    x, y = to_lcc.transform(lon, lat)
    d = grid["size_km"] * 1000.0
    return (y - sy) / d + grid["sync_y"] - 1.0, (x - sx) / d + grid["sync_x"] - 1.0, lon


def fbm_ridged(shape, seed, octaves=5, base_px=14.0):
    rng = np.random.default_rng(seed)
    out = np.zeros(shape)
    amp, scale, norm = 1.0, base_px, 0.0
    for _ in range(octaves):
        n = rng.standard_normal((int(shape[0] / scale) + 3, int(shape[1] / scale) + 3))
        r, c = np.mgrid[0:shape[0], 0:shape[1]] / scale
        v = ndimage.map_coordinates(n, [r + 1, c + 1], order=3, mode="reflect")
        out += amp * (1.0 - np.abs(np.tanh(v)))
        norm += amp
        amp *= 0.5
        scale /= 2.0
    return out / norm


def build_terrain(shgt, grid):
    X, Y = scene_xy()
    rr, cc, _ = hrrr_index(grid, X.ravel(), Y.ravel())
    h_hrrr = ndimage.map_coordinates(shgt, [rr, cc], order=3, mode="nearest").reshape(N, N)
    tb = np.load(DATA_INTERIM / "terrain_20m.npy")
    dst = np.full((N, N), np.nan, np.float32)
    reproject(tb, dst, src_transform=from_origin(LATTICE.x0, LATTICE.y1, 20.0, 20.0), src_crs=CRS, src_nodata=np.nan,
              dst_transform=from_origin(X0, Y1, PX, PX), dst_crs=CRS, dst_nodata=np.nan, resampling=Resampling.average)
    valid = np.isfinite(dst)
    w = np.clip(ndimage.distance_transform_edt(valid) / 8.0, 0, 1)
    h = np.where(valid, w * np.nan_to_num(dst) + (1 - w) * h_hrrr, h_hrrr)
    # Mountain detail (visual only): ridged fractal noise where the 3 km terrain is all we have
    rough = np.clip((h_hrrr - 1310.0) / 800.0, 0, 1) * (1 - w)
    slope = np.hypot(*np.gradient(ndimage.gaussian_filter(h_hrrr, 2), PX))
    rough *= np.clip(0.35 + slope * 8.0, 0, 1.4)
    detail = fbm_ridged((N, N), 11) - 0.55
    h = h + rough * detail * 520.0
    return h, valid


def build_lake():
    """100 m lakebed heights (0.1 m steps above 1270 m NAVD88) and arm labels over the lattice."""
    tb = np.load(DATA_INTERIM / "terrain_20m.npy")
    arms = np.load(DATA_INTERIM / "arms_20m.npy")
    f = 5
    ny, nx = tb.shape[0] // f, tb.shape[1] // f
    t = tb[:ny * f, :nx * f].reshape(ny, f, nx, f)
    a = arms[:ny * f, :nx * f].reshape(ny, f, nx, f)
    with np.errstate(invalid="ignore"):
        hm = np.nanmean(t, axis=(1, 3))
    lab = np.zeros((ny, nx), np.uint8)
    for k in (1, 2):
        cnt = (a == k).sum(axis=(1, 3))
        lab[cnt > (f * f) / 2] = k
    q = np.clip(np.round((hm - 1270.0) / 0.1), 0, 254)
    q[~np.isfinite(hm) | (lab == 0)] = 255
    return q.astype(np.uint8), lab


def winds_lattice(hours):
    """HRRR 10 m winds on the model's 1 km lattice (already earth-relative), for a storm
    whose ARL file wasn't kept. Points beyond the lattice take the nearest edge value; the
    800 hPa layer is not available, so both heights use the 10 m wind."""
    from gsl_dust import hrrr
    u = hrrr.load("u10", hours[0], hours[-1] + pd.Timedelta(hours=1))
    v = hrrr.load("v10", hours[0], hours[-1] + pd.Timedelta(hours=1))
    c = X0 + (np.arange(WIND_N) + 0.5) * (X1 - X0) / WIND_N
    r = Y1 - (np.arange(WIND_N) + 0.5) * (Y1 - Y0) / WIND_N
    WX, WY = np.meshgrid(c, r)
    col = np.clip((WX - LATTICE.x0) / CELL_M - 0.5, 0, LATTICE.nx - 1)
    row = np.clip((LATTICE.y1 - WY) / CELL_M - 0.5, 0, LATTICE.ny - 1)
    out = np.zeros((len(hours), 2, 2, WIND_N, WIND_N), np.float32)
    for i in range(len(hours)):
        for k, f in enumerate((u[i], v[i])):
            g = ndimage.map_coordinates(np.nan_to_num(np.asarray(f, float)), [row, col], order=1, mode="nearest")
            out[i, 0, k] = out[i, 1, k] = g
    return out


def winds(storm):
    a, b = __import__("web_level_sweep").STORMS[storm]
    if STORM_FILES[storm] is None:
        hours = pd.date_range(pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC"), freq="h", inclusive="left")
        return hours, winds_lattice(hours)
    frames = {}
    grid = None
    for day in STORM_FILES[storm]:
        rec, grid = arl_records(DATA_INTERIM / "hysplit_met" / f"hrrr_utah_{day}.arl")
        frames.update(rec)
    hours = pd.date_range(pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC"), freq="h", inclusive="left")
    c = X0 + (np.arange(WIND_N) + 0.5) * (X1 - X0) / WIND_N
    r = Y1 - (np.arange(WIND_N) + 0.5) * (Y1 - Y0) / WIND_N
    WX, WY = np.meshgrid(c, r)
    rr, cc, lon = hrrr_index(grid, WX.ravel(), WY.ravel())
    ang = np.deg2rad(np.sin(np.deg2rad(38.5)) * (lon + 97.5))  # HRRR grid-relative -> earth-relative
    out = np.zeros((len(hours), 2, 2, WIND_N, WIND_N), np.float32)
    for i, t in enumerate(hours):
        for j, (lvl, un, vn) in enumerate(WIND_LEVELS.values()):
            ug = ndimage.map_coordinates(frames[(t, lvl, un)], [rr, cc], order=1, mode="nearest")
            vg = ndimage.map_coordinates(frames[(t, lvl, vn)], [rr, cc], order=1, mode="nearest")
            out[i, j, 0] = (np.cos(ang) * ug + np.sin(ang) * vg).reshape(WIND_N, WIND_N)
            out[i, j, 1] = (-np.sin(ang) * ug + np.cos(ang) * vg).reshape(WIND_N, WIND_N)
    return hours, out


def to_px(geom):
    def ring(cs):
        return [[round((x - X0) / PX, 1), round((Y1 - y) / PX, 1)] for x, y in cs]
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    return [ring(p.exterior.coords) for p in polys if p.area > 4e6]


def main():
    rec, grid = arl_records(DATA_INTERIM / "hysplit_met" / "hrrr_utah_20220503.arl")
    shgt = rec[(pd.Timestamp("2022-05-03 00:00", tz="UTC"), 0, "SHGT")]
    H, tb_valid = build_terrain(shgt, grid)
    L, A = build_lake()

    sw = np.load(DATA_INTERIM / "web" / "level_sweep.npz")
    cells = np.load(DATA_INTERIM / "central_per_cell.npz")["cells"]
    X, Y = LATTICE.centers()
    cx, cy = X.ravel()[cells], Y.ravel()[cells]
    phi = surface_survey.erodible_fraction(cx, cy)
    zones, zone_of_cell = hysplit_run.zones()
    lakebed_poly = unary_union([box(x - CELL_M / 2, y - CELL_M / 2, x + CELL_M / 2, y + CELL_M / 2) for x, y in zip(cx, cy)])
    valley = boundaries.valley_receptor_utm(lakebed_poly).simplify(250)

    # Source regions for the explorer's breakdown (zone centroids)
    zlat, zlon = zones.lat.to_numpy(), zones.lon.to_numpy()
    region_names = ["Farmington Bay", "Bear River & Ogden Bays", "South shore & Antelope Island", "West side & north arm"]
    zone_region = np.full(len(zones), 2)
    zone_region[zlon < -112.45] = 3
    zone_region[(zlat >= 41.15) & (zlon > -112.35)] = 1
    zone_region[(zlon > -112.22) & (zlat > 40.85) & (zlat < 41.15)] = 0

    em = sw["emitted_cell"]
    em_q = np.round(255 * np.sqrt(em / em.max())).astype(np.uint8)

    runs = pd.read_csv(ROOT / "results" / "tables" / "runs.csv")
    j = runs[runs.run.str.startswith("joint/")].copy()
    j["scen"] = j.run.str.split("/").str[1]
    piv = j.pivot_table(index="member", columns="scen", values="R_kg")
    ens = []
    for name, ft in decisions.SCENARIO_LEVELS_NGVD29_FT.items():
        red = 1 - piv[name] / piv["record_low_4188.5"]
        ens.append({"level": ft, "R_p05_t": float(piv[name].quantile(.05) / 1e3), "R_p95_t": float(piv[name].quantile(.95) / 1e3),
                    "red_p05": float(red.quantile(.05)), "red_p95": float(red.quantile(.95))})
    obs = runs[runs.run == "central/observed"].iloc[0]

    storms = {}
    for k in STORM_FILES:
        hours, w = winds(k)
        storms[k] = {"hours": [h.isoformat() for h in hours], "wind": enc(np.clip(np.round(w * 2), -127, 127), np.int8),
                     "upper_air": STORM_FILES[k] is not None,
                     "e_zone": enc(sw[f"storm_{k}_e_zone"], np.float32), "arrival": enc(sw[f"storm_{k}_arrival"], np.float32)}

    to_ll = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    places = {"Salt Lake City": (-111.891, 40.761), "Ogden": (-111.973, 41.223), "Farmington": (-111.887, 40.980),
              "Antelope Island": (-112.215, 40.955), "Farmington Bay": (-112.06, 41.02), "Bear River Bay": (-112.22, 41.38),
              "Gunnison Bay (north arm)": (-112.72, 41.33), "Gilbert Bay (south arm)": (-112.42, 40.98),
              "Stansbury Island": (-112.50, 40.84), "Promontory Point": (-112.47, 41.24),
              "West Valley City": (-112.001, 40.692), "Wasatch Range": (-111.70, 40.82), "Oquirrh Mountains": (-112.17, 40.55)}
    labels = []
    for name, (lon, lat) in places.items():
        x, y = to_ll.transform(lon, lat)
        labels.append({"name": name, "px": [round((x - X0) / PX, 1), round((Y1 - y) / PX, 1)]})

    scene = {
        "about": __doc__,
        "extent_utm": [X0, X1, Y0, Y1], "n": N, "px_m": PX,
        "height_dm": enc(np.round(H * 10), np.uint16),
        "lake": {"origin_utm": [LATTICE.x0, LATTICE.y1], "px_m": 100.0, "h_q": enc(L, np.uint8), "arm": enc(A, np.uint8),
                 "h0_m": 1270.0, "dh_m": 0.1},
        "lattice": {"x0": LATTICE.x0, "y1": LATTICE.y1, "nx": LATTICE.nx, "ny": LATTICE.ny, "cells": enc(cells, np.uint16),
                    "phi": enc(np.round(phi * 255), np.uint8), "zone_of_cell": enc(zone_of_cell, np.uint8)},
        "datum_offset_ft": float(ngvd29_ft_to_navd88_ft(0.0)),
        "levels": [float(v) for v in sw["level"]],
        "R_t": [round(float(v) / 1e3, 3) for v in sw["R_kg"]],
        "R_As_kg": [round(float(v), 4) for v in sw["R_As_kg"]],
        "emitted_t": [round(float(v) / 1e3, 2) for v in sw["emitted_cell"].sum(1)],
        "exposed_km2": [round(float(v), 1) for v in sw["exposed_km2"]],
        "emitting_km2": [round(float(v), 2) for v in sw["emitting_km2"]],
        "monthly_t": enc(sw["monthly_t"], np.float32),
        "emitted_cell_q": enc(em_q, np.uint8),
        "emitted_zone": enc(sw["emitted_zone"], np.float32), "arrived_zone": enc(sw["arrived_zone"], np.float32),
        "ensemble": ens,
        "regions": region_names, "zone_region": zone_region.tolist(),
        "observed_2022": {"R_t": float(obs.R_kg / 1e3), "R_As_kg": float(obs.R_As_kg)},
        "scenarios": decisions.SCENARIO_LEVELS_NGVD29_FT,
        "low_2022_ft": 4188.5, "high_2022_ft": 4191.4, "healthy_ft": [4198.0, 4205.0],
        "storms": storms,
        "valley_px": to_px(valley),
        "labels": labels,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(scene, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB); height {H.min():.0f}-{H.max():.0f} m")


if __name__ == "__main__":
    main()
