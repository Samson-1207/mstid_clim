from pathlib import Path
import h5py
import numpy as np
import pandas as pd

from .plots import plot_acf_map, plot_track

TABLE_COLUMNS = ["date", "UT", "activity_percent", "coverage", "valid_lags", "median_acf",
                 "phase_speed", "azimuth_deg", "period_min", "period_r2", "wavelength_km",
                 "lat_slope", "lon_slope", "vector_r2", "boundary_hit_fraction",
                 "speed_first_half", "azimuth_first_half", "speed_second_half", "azimuth_second_half",
                 "paper_pass"]

def utc_day(date):
    t = pd.Timestamp(date)
    return (t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")).normalize()
      
def load_day(grid_file, date):
    with h5py.File(grid_file, "r") as f:
        t_unix = f["time_unix"][:].astype("int64")   
        lat = f["latitude"][:].astype(float)
        lon = f["longitude"][:].astype(float)
        dtec = f["dtec"][:].astype(float)
        tec = f["tec"][:].astype(np.float32) if "tec" in f else np.full_like(dtec, np.nan)
        count = f["count"][:] if "count" in f else None

    if count is not None:
        dtec[count == 0] = np.nan
        tec[count == 0] = np.nan

    iy, ix = np.argsort(lat), np.argsort(lon)
    lat, lon = lat[iy], lon[ix]
    dtec, tec = dtec[:, iy][:, :, ix], tec[:, iy][:, :, ix]

    dt_s = int(np.median(np.diff(np.unique(t_unix))))
    day0 = int(utc_day(date).timestamp())
    full = np.arange(day0, day0 + 86400, dt_s)
    pos = np.searchsorted(full, t_unix)
    good = (pos < len(full)) & (full[np.minimum(pos, len(full) - 1)] == t_unix)
    dtec_full = np.full((len(full),) + dtec.shape[1:], np.nan, np.float32)
    tec_full = np.full_like(dtec_full, np.nan)
    dtec_full[pos[good]], tec_full[pos[good]] = dtec[good], tec[good]
    return pd.to_datetime(full, unit="s", utc=True), lat, lon, dtec_full, tec_full, dt_s / 60


def box_geometry(box_lat, box_lon, dt_min, max_search=300, lon_scale=1):
    lat_km = 111.32 * float(np.median(np.diff(box_lat)))
    lon_km = 111.32 * np.cos(np.deg2rad(np.mean(box_lat))) * float(np.median(np.diff(box_lon))) * lon_scale
    return {"dt_min": dt_min, "lat_km": lat_km, "lon_km": lon_km,
            "max_lat_lag": min(int(round(max_search / lat_km)), len(box_lat) - 1),
            "max_lon_lag": min(int(round(max_search / lon_km)), len(box_lon) - 1)}

 
def overlap(n, lag):
    if abs(lag) >= n:
        return slice(0, 0), slice(0, 0)
    return (slice(0, n - lag), slice(lag, n)) if lag >= 0 else (slice(-lag, n), slice(0, n + lag))


def half_window_pairs(nt, lag):
     
    middle = np.arange(max(nt - abs(lag), 0)) + abs(lag) / 2
    centre = (nt - 1) / 2
    return middle < centre if lag < 0 else middle > centre


def acf_map(cube, lag_min, geo, min_pairs=50, split_halves=False, max_lat_lag=None, max_lon_lag=None):
     
    max_lat_lag = geo["max_lat_lag"] if max_lat_lag is None else max_lat_lag
    max_lon_lag = geo["max_lon_lag"] if max_lon_lag is None else max_lon_lag
    lag = int(round(lag_min / geo["dt_min"]))
    nt, ny, nx = cube.shape
    a3, b3 = (cube[:nt - lag], cube[lag:]) if lag >= 0 else (cube[-lag:], cube[:nt + lag])
    if split_halves and lag != 0:
        keep = half_window_pairs(nt, lag)
        a3, b3 = a3[keep], b3[keep]

    lat_lags = np.arange(-min(max_lat_lag, ny - 1), min(max_lat_lag, ny - 1) + 1)
    lon_lags = np.arange(-min(max_lon_lag, nx - 1), min(max_lon_lag, nx - 1) + 1)
    corr = np.full((len(lat_lags), len(lon_lags)), np.nan)

    for iy, dy in enumerate(lat_lags):
        ya, yb = overlap(ny, int(dy))
        for ix, dx in enumerate(lon_lags):
            xa, xb = overlap(nx, int(dx))
            a, b = a3[:, ya, xa].ravel(), b3[:, yb, xb].ravel()
            good = np.isfinite(a) & np.isfinite(b)
            if good.sum() < min_pairs:
                continue
            a, b = a[good] - a[good].mean(), b[good] - b[good].mean()
            denom = np.sqrt((a * a).sum() * (b * b).sum())
            if denom > 0:
                corr[iy, ix] = (a * b).sum() / denom
    return corr, lat_lags, lon_lags

def parabolic_offset(f_minus, f0, f_plus):
    if not np.isfinite([f_minus, f0, f_plus]).all():
        return 0
    denom = f_minus - 2 * f0 + f_plus
    return float(np.clip(0.5 * (f_minus - f_plus) / denom, -0.5, 0.5)) if denom != 0 else 0


def local_peaks(corr, lat_lags, lon_lags, geo, acf_thresh=0.4, subcell=True):
    out, (ny, nx) = [], corr.shape
    for iy in range(ny):
        for ix in range(nx):
            v = corr[iy, ix]
            if not np.isfinite(v) or v < acf_thresh:
                continue
            if v < np.nanmax(corr[max(0, iy - 1):iy + 2, max(0, ix - 1):ix + 2]):
                continue
            fy = parabolic_offset(corr[iy - 1, ix], v, corr[iy + 1, ix]) if subcell and 0 < iy < ny - 1 else 0.0
            fx = parabolic_offset(corr[iy, ix - 1], v, corr[iy, ix + 1]) if subcell and 0 < ix < nx - 1 else 0.0
            lat_lag, lon_lag = float(lat_lags[iy] + fy), float(lon_lags[ix] + fx)
            out.append({"acf": float(v), "lat_lag": lat_lag, "lon_lag": lon_lag,
                        "north_km": lat_lag * geo["lat_km"], "east_km": lon_lag * geo["lon_km"]})
    return out


def track_side(cube, lags, geo, acf_thresh, vmax, min_pairs, subcell, split_halves):
    rows, prev_t, prev_pos, vel = [], 0.0, np.zeros(2), None
    for lag in lags:
        corr, lat_lags, lon_lags = acf_map(cube, lag, geo, min_pairs, split_halves)
        max_step_km = vmax * abs(lag - prev_t) * 60 / 1000
        best = None
        for c in local_peaks(corr, lat_lags, lon_lags, geo, acf_thresh, subcell):
            pos = np.array([c["east_km"], c["north_km"]])
            if np.linalg.norm(pos - prev_pos) > 1.05 * max_step_km:
                continue                                          
            pred = prev_pos if vel is None else prev_pos + vel * (lag - prev_t)
            err = np.linalg.norm(pos - pred) / max(max_step_km, 1e-9)
            score = c["acf"] - (0.6 if vel is None else 1.2) * err ** 2
            if best is None or score > best[0]:
                best = (score, c, pos)
        if best is None:
            rows.append({"time_lag_min": int(lag), "lat_lag_cells": np.nan, "lon_lag_cells": np.nan, "max_acf": np.nan})
            continue
        _, chosen, pos = best
        step_vel = (pos - prev_pos) / (lag - prev_t)
        vel = step_vel if vel is None else 0.6 * vel + 0.4 * step_vel
        prev_pos, prev_t = pos, lag
        rows.append({"time_lag_min": int(lag), "lat_lag_cells": chosen["lat_lag"],
                     "lon_lag_cells": chosen["lon_lag"], "max_acf": chosen["acf"]})
    return pd.DataFrame(rows)


def track_peak(cube, time_lags, geo, acf_thresh=0.4, vmax=300, min_pairs=50, subcell=True, split_halves=True):
    pos_lags = sorted(t for t in time_lags if t > 0)
    neg_lags = sorted((t for t in time_lags if t < 0), reverse=True)
    zero = pd.DataFrame([{"time_lag_min": 0, "lat_lag_cells": 0, "lon_lag_cells": 0, "max_acf": 1}])
    args = (geo, acf_thresh, vmax, min_pairs, subcell, split_halves)
    track = pd.concat([track_side(cube, neg_lags, *args).iloc[::-1], zero,
                       track_side(cube, pos_lags, *args)], ignore_index=True)
    return track.sort_values("time_lag_min").reset_index(drop=True)

 
def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    g = np.isfinite(x) & np.isfinite(y)
    x, y = x[g], y[g]
    if len(x) == 0:
        return np.nan
    w = 1 / np.maximum(np.abs(y), 1)
    denom = np.sum(w * x * x)
    return np.sum(w * x * y) / denom if denom else np.nan


def velocity(t, y, x, geo):
    lat_slope, lon_slope = slope(t, y), slope(t, x)
    v_north = lat_slope * geo["lat_km"] * 1000 / 60
    v_east = lon_slope * geo["lon_km"] * 1000 / 60
    return lat_slope, lon_slope, float(np.hypot(v_east, v_north)), float((np.degrees(np.arctan2(v_east, v_north)) + 360) % 360)


def activity(dtec_box, tec_box, times, center_time):
    sel = (times >= center_time - pd.Timedelta("30min")) & (times <= center_time + pd.Timedelta("30min"))
    d, t = dtec_box[sel], tec_box[sel]
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.nan
    mean_tec = np.nanmean(t) if np.isfinite(t).any() else np.nan
    return float(np.std(d) / mean_tec) if np.isfinite(mean_tec) and mean_tec > 0 else np.nan


def estimate_period(cube, geo, min_pairs=50, trial_periods=np.arange(15, 60.5, 2), max_lag_min=75):
    lags = np.arange(0, max_lag_min + geo["dt_min"], geo["dt_min"])
    y = np.array([acf_map(cube, float(lag), geo, min_pairs, False, 0, 0)[0][0, 0] for lag in lags])
    g = np.isfinite(y)
    x, y = lags[g], y[g]
    if len(x) < 4:
        return np.nan, np.nan
    best_p, best_r2 = np.nan, -np.inf
    for p in trial_periods:
        basis = np.column_stack([np.cos(2 * np.pi * x / p), np.ones_like(x)])
        coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
        ss_res, ss_tot = np.sum((y - basis @ coef) ** 2), np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        if np.isfinite(r2) and r2 > best_r2:
            best_p, best_r2 = p, r2
    return float(best_p), float(best_r2)


def propagation(cube, geo, time_lags, acf_thresh=0.4, vmax=300, min_pairs=50, subcell=True, split_halves=True):

    track = track_peak(cube, time_lags, geo, acf_thresh, vmax, min_pairs, subcell, split_halves)
    valid = (track["time_lag_min"] != 0) & np.isfinite(track["max_acf"]) & (track["max_acf"] > acf_thresh)
    t = track.loc[valid, "time_lag_min"].to_numpy(float)
    y = track.loc[valid, "lat_lag_cells"].to_numpy(float)
    x = track.loc[valid, "lon_lag_cells"].to_numpy(float)
    out = {"track": track, "valid_lags": len(t), "median_acf": float(track.loc[valid, "max_acf"].median()) if len(t) else np.nan}

    if len(t) >= 2:
        out["lat_slope"], out["lon_slope"], out["phase_speed"], out["azimuth_deg"] = velocity(t, y, x, geo)
        ss0 = np.sum(y ** 2 + x ** 2)
        out["vector_r2"] = float(1 - np.sum((y - out["lat_slope"] * t) ** 2 + (x - out["lon_slope"] * t) ** 2) / ss0) if ss0 > 0 else np.nan
        edge = (np.abs(y) >= geo["max_lat_lag"] - 0.75) | (np.abs(x) >= geo["max_lon_lag"] - 0.75)
        out["boundary_hit_fraction"] = float(np.mean(edge))
    else:
        for k in ("lat_slope", "lon_slope", "phase_speed", "azimuth_deg", "vector_r2", "boundary_hit_fraction"):
            out[k] = np.nan

    for name, side in (("first_half", t < 0), ("second_half", t > 0)):
        speed = az = np.nan
        if side.sum() >= 2:
            _, _, speed, az = velocity(t[side], y[side], x[side], geo)
        out[f"speed_{name}"], out[f"azimuth_{name}"] = speed, az

    out["period_min"], out["period_r2"] = estimate_period(cube, geo, min_pairs)
    out["wavelength_km"] = out["phase_speed"] * out["period_min"] * 60 / 1000 \
        if np.isfinite(out["phase_speed"]) and np.isfinite(out["period_min"]) else np.nan
    return out

 
def detect_mstid_day(grid_file, date,
                     acf_latR=(60, 65), acf_lonR=(15, 20), window_h=2,
                     time_lags=(-50, -40, -30, -20, -10, 10, 20, 30, 40, 50),
                     acf_thresh=0.4, min_pairs=50, max_search=300, vmax=400, lon_scale=1.6,
                     subcell=True, independent_neg_lags=True,
                     acti_thresh=0.01, valid_lags=5, r2min=0.85, hit_frac=0.35,
                     diag_dir=None, top_N=4):
     
    date = utc_day(date)
    times, lat, lon, dtec, tec, dt_min = load_day(grid_file, date)
    lat_sel = (lat >= acf_latR[0]) & (lat <= acf_latR[1])
    lon_sel = (lon >= acf_lonR[0]) & (lon <= acf_lonR[1])
    geo = box_geometry(lat[lat_sel], lon[lon_sel], dt_min, max_search, lon_scale)
    dtec_box = dtec[:, lat_sel][:, :, lon_sel]
    tec_box = tec[:, lat_sel][:, :, lon_sel]

    rows, tracks, cubes = [], {}, {}
    for h in range(0, 24, window_h):
        start = date + pd.Timedelta(hours=h)
        idx = np.where((times >= start) & (times < start + pd.Timedelta(hours=window_h)))[0]
        if len(idx) < int(round(window_h * 60 / dt_min)) // 2 or not np.isfinite(dtec_box[idx]).any():
            rows.append({"UT": h, "paper_pass": False})
            continue

        w = slice(idx[0], idx[-1] + 1)
        cube = dtec_box[w]
        act = activity(cube, tec_box[w], times[w], start + pd.Timedelta(hours=window_h / 2))
        fit = propagation(cube, geo, time_lags, acf_thresh, vmax, min_pairs, subcell, independent_neg_lags)
        tracks[h], cubes[h] = fit.pop("track"), cube

        fit["paper_pass"] = bool(np.isfinite(act) and act > acti_thresh
                                 and fit["valid_lags"] >= valid_lags
                                 and np.isfinite(fit["vector_r2"]) and fit["vector_r2"] >= r2min
                                 and np.isfinite(fit["boundary_hit_fraction"]) and fit["boundary_hit_fraction"] <= hit_frac)
        rows.append({"UT": h, "activity_percent": 100 * act if np.isfinite(act) else np.nan,
                     "coverage": float(np.isfinite(cube).mean()), **fit})

    table = pd.DataFrame(rows)
    table.insert(0, "date", date.strftime("%Y-%m-%d"))
    table = table.reindex(columns=TABLE_COLUMNS).sort_values("UT").reset_index(drop=True)

    if diag_dir is not None:
        ranked = table.sort_values(["paper_pass", "vector_r2", "valid_lags"], ascending=False).reset_index(drop=True)
        for rank, row in ranked.head(top_N).iterrows():
            h = int(row["UT"])
            if h not in tracks:
                continue
            out = Path(diag_dir) / f"{date:%Y%m%d}" / f"candidate_{rank + 1:02d}_UT{h:02d}"
            out.mkdir(parents=True, exist_ok=True)
            track = tracks[h]
            track.to_csv(out / "acf_peak_track.csv", index=False)
            for lag in (-40, -30, -20, -10, 0, 10, 20, 30, 40):
                corr, lat_lags, lon_lags = acf_map(cubes[h], lag, geo, min_pairs, independent_neg_lags)
                plot_acf_map(corr, lat_lags, lon_lags, lag, track[track["time_lag_min"] == lag], out / f"acf_{lag:+03d}min.png")
            plot_track(track, row["lat_slope"], row["lon_slope"], time_lags, acf_thresh, out / "acf_regression.png")
    return table
