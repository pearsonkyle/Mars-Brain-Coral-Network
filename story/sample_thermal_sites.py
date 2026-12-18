"""Sample TES albedo and THEMIS night IR at the vetted sites (as run; paths are the analysis machine's).

Writes ``story/data/vetted_sites_albedo_nightir.csv``. Inputs: USGS ``Mars_MGS_TES_Albedo_mosaic_global_7410m.tif``
(Christensen et al. 2001) and the ASU/USGS THEMIS night-IR v14 mosaic, read over HTTP. The night-IR values are
8-bit stretched brightness, not temperatures: compare them only within a scene. Needs rasterio.
"""

# ruff: noqa
import sys, time, numpy as np, pandas as pd, rasterio
from rasterio.windows import Window

R_THEMIS = 3396190.0
R_TES = 3396000.0
d = pd.read_csv(
    "/mnt/project-files/frost-heave-bands/brain_terrain_candidates_by_tier.csv"
)
d = d[d.vet.isin(["yes", "maybe", "no"])].reset_index(drop=True)
half = 150
wins = np.zeros((len(d), 2 * half, 2 * half), np.uint8)
alb = np.full(len(d), np.nan)
c5 = np.full(len(d), np.nan)
ann = np.full(len(d), np.nan)
with rasterio.open("tes_albedo.tif") as r:
    a = r.read(1)
    for i, (lat, lon) in enumerate(zip(d.lat, d.lon)):
        lo = ((lon + 180) % 360) - 180
        rr, cc = r.index(np.radians(lo) * R_TES, np.radians(lat) * R_TES)
        v = a[rr, cc]
        alb[i] = v if v > -1e30 else np.nan
with rasterio.Env(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"
):
    with rasterio.open(
        "/vsicurl/https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Mars_MO_THEMIS-IR-Night_mosaic_60N60S_100m_v14.tif"
    ) as r:
        for i, (lat, lon) in enumerate(zip(d.lat, d.lon)):
            if abs(lat) > 59:
                continue
            lo = lon % 360
            row, col = r.index(
                np.radians(lo - 180) * R_THEMIS, np.radians(lat) * R_THEMIS
            )
            for k in range(4):
                try:
                    w = r.read(
                        1,
                        window=Window(col - half, row - half, 2 * half, 2 * half),
                        boundless=True,
                        fill_value=0,
                    )
                    break
                except Exception as e:
                    print("retry", i, e, flush=True)
                    time.sleep(5)
            wins[i] = w
            v = w.astype(float)
            v[v == 0] = np.nan
            c5[i] = np.nanmean(v[half - 25 : half + 25, half - 25 : half + 25])
            yy, xx = np.mgrid[-half:half, -half:half]
            rr = np.hypot(yy, xx)
            ann[i] = np.nanmedian(v[(rr > 75) & (rr < 150)])
            if i % 20 == 0:
                print(i, flush=True)
d["tes_albedo"] = alb
d["night_ir_centre5km"] = c5
d["night_ir_annulus"] = ann
d.to_csv("site_thermal.csv", index=False)
np.savez_compressed("night_windows.npz", wins=wins, names=d.name.values)
print("done")
