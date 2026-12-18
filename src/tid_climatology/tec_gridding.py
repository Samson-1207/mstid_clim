from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd
from .download_los import LOS_NAME

def read_stations(csv_file):
    df = pd.read_csv(csv_file)
    return set(df["station"].astype(str).str.strip().str.upper())

def decode_site(arr):
    arr = np.asarray(arr)
    arr = np.char.decode(arr, "utf-8", errors="ignore") if arr.dtype.kind =="S" else arr.astype(str)
    return np.char.upper(np.char.strip(arr))

def read_los(los_file, stations, lat_range, lon_range, elv_min, chunk_size=500_000):
    station_array = np.array(sorted(stations))
    parts = []

    with h5py.File(los_file, "r") as f:
        table = f["Data"]["Table Layout"]
        for start in range(0, len(table), chunk_size):
            chunk = table[start:start + chunk_size]
            site = decode_site(chunk["gps_site"])
            lat = chunk["gdlat"].astype(float)
            lon = chunk["glon"].astype(float)
            lon = np.where(lon > 180, lon - 360, lon)
            elev = chunk["elm"].astype(float)
            tec = chunk["tec"].astype(float)

            keep = (np.isfinite(tec) & (lat >= lat_range[0]) & (lat <= lat_range[1])
                    & (lon >= lon_range[0]) & (lon <= lon_range[1])
                    & (elev >= elv_min))

            if station_array is not None:
                 keep &= np.isin(site, station_array)
            if not keep.any():
                 continue

            parts.append(pd.DataFrame({"time": pd.to_datetime(chunk["ut1_unix"][keep].astype(float), unit="s", utc=True),
                                       "gps_site": site[keep], "sat_id": chunk["sat_id"][keep], "gdlat": lat[keep],
                                         "glon": lon[keep], "tec": tec[keep]}))

    if not parts:
        return pd.DataFrame(columns=["time", "gps_site", "sat_id", "gdlat", "glon", "tec"])

    return pd.concat(parts, ignore_index = True).sort_values("time").reset_index(drop=True)

    

def add_dtec(df, detrend_window="60min", detrend_min_periods=10):
    pieces = []
    for _, g in df.groupby(["gps_site", "sat_id"], sort=False):
        g = g.sort_values("time").set_index("time")
        background = g["tec"].rolling(detrend_window, center=True, min_periods=detrend_min_periods).mean()
        g = g.reset_index()
        g["dtec"] = g["tec"].to_numpy() - background.to_numpy()
        pieces.append(g)
    if not pieces:
        return df.assign(dtec=np.nan)
    return pd.concat(pieces, ignore_index=True).sort_values("time").reset_index(drop=True)


def grid_tec_dtec(df, lat_range, lon_range, grid_dlat=0.25, grid_dlon=0.4, cadence="5min"):
    lat_edges = lat_range[0] + np.arange(np.ceil((lat_range[1] - lat_range[0]) / grid_dlat) + 1)*grid_dlat
    lon_edges = lon_range[0] + np.arange(np.ceil((lon_range[1] - lon_range[0]) /grid_dlon) + 1)*grid_dlon

    step = pd.Timedelta(cadence)
    time_bin = df["time"].dt.floor(cadence)
    t0 = time_bin.min()
    k = ((time_bin - t0) // step).astype(int).to_numpy()
    times = pd.DatetimeIndex([t0 + i * step for i in range(k.max() + 1)])

    shape = (len(times), len(lat_edges) - 1, len(lon_edges) - 1)
    tec = np.full(shape, np.nan, np.float32)
    dtec = np.full(shape, np.nan, np.float32)
    count = np.zeros(shape, np.uint16)

    for i, sub in df.groupby(k, sort=False):
        xy, bins = (sub["gdlat"], sub["glon"]), (lat_edges, lon_edges)
        n, _, _ = np.histogram2d(*xy, bins=bins)
        tec_sum, _, _ = np.histogram2d(*xy, bins=bins, weights=sub["tec"])
        dtec_sum, _, _ = np.histogram2d(*xy, bins=bins, weights=sub["dtec"])
        with np.errstate(divide="ignore", invalid="ignore"):
            tec[i], dtec[i] = np.where(n > 0, tec_sum / n, np.nan), np.where(n > 0, dtec_sum / n, np.nan)
        count[i] = n

    return {"times": times, "lat_edges": lat_edges, "lon_edges": lon_edges,
            "latitude": (lat_edges[:-1] + lat_edges[1:]) / 2, "longitude": (lon_edges[:-1] + lon_edges[1:]) / 2,
            "tec": tec, "dtec": dtec, "count": count}


def save_grid(grid, h5_file, attrs):
    with h5py.File(h5_file, "w") as f:
        f.create_dataset("time_unix", data=np.array([int(t.timestamp()) for t in grid["times"]], dtype=np.int64))
        f.create_dataset("latitude", data=grid["latitude"].astype(np.float32))
        f.create_dataset("longitude", data=grid["longitude"].astype(np.float32))
        for name in ("tec", "dtec", "count"):
            f.create_dataset(name, data=grid[name], compression="gzip")
        for key, value in attrs.items():
            f.attrs[key] = value


def grid_file_name(los_file, cadence="5min"):
    m = LOS_NAME.match(Path(los_file).name)
    return f"los_{m.group(1)}.{m.group(2)}_gridded_tec_dtec_{cadence}.h5"


def find_grid(date, grid_dir):
    tag = pd.Timestamp(date).strftime("%Y%m%d")
    files = sorted(Path(grid_dir).glob(f"los_{tag}*_gridded_tec_dtec_*.h5"))
    return files[-1] if files else None


def grid_day(los_file, grid_dir, stations, lat_range=(52, 72), lon_range=(5, 35), elv_min=30,
             detrend_window="60min", detrend_min_periods=10, grid_dlat=0.25, grid_dlon=0.4, cadence="5min"):
    df = read_los(los_file, stations, lat_range, lon_range, elv_min)
    print(f"  rays in area: {len(df):,}")
    if df.empty:
        return None

    df = add_dtec(df, detrend_window, detrend_min_periods)
    df = df[np.isfinite(df["tec"]) & np.isfinite(df["dtec"])]
    print(f"  rays with dTEC: {len(df):,}")
    if df.empty:
        return None

    grid = grid_tec_dtec(df, lat_range, lon_range, grid_dlat, grid_dlon, cadence)
    Path(grid_dir).mkdir(parents=True, exist_ok=True)
    h5_file = Path(grid_dir) / grid_file_name(los_file, cadence)
    attrs = {
        "source_file": Path(los_file).name, "detrend_window": detrend_window,
        "detrend_min_periods": detrend_min_periods, "grid_dlat_deg": grid_dlat, "grid_dlon_deg": grid_dlon,
        "plot_cadence": cadence, "elevation_min_deg": elv_min,
        "latitude_range_deg": lat_range, "longitude_range_deg": lon_range}
    with TemporaryDirectory(dir=grid_dir) as temporary:
        pending = Path(temporary) / h5_file.name
        save_grid(grid, pending, attrs)
        pending.replace(h5_file)
    return h5_file
