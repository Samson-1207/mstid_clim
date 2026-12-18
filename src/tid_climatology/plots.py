import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
from PIL import Image


def read_grid(grid_file):
    with h5py.File(grid_file, "r") as f:
        times = pd.to_datetime(f["time_unix"][:], unit="s", utc=True)
        lat = f["latitude"][:]
        lon = f["longitude"][:]
        tec = f["tec"][:]
        dtec = f["dtec"][:]
        count= f["count"][:]
    tec[count==0] = np.nan
    dtec[count==0] = np.nan
    lat_edges = np.append(lat - np.median(np.diff(lat))/2, lat[-1] + np.median(np.diff(lat))/2)
    lon_edges = np.append(lon - np.median(np.diff(lon))/2, lon[-1] + np.median(np.diff(lon))/2)
    return times, lat_edges, lon_edges, tec, dtec
    

def draw(ax, grid, lat_edges, lon_edges, kind, dtec_lim, tec_lims):
    if kind == "dtec":
        mesh = ax.pcolormesh(lon_edges, lat_edges, grid, cmap = "seismic",norm=TwoSlopeNorm(vmin=-dtec_lim, vcenter=0, vmax=dtec_lim), shading="flat")

    else:
        mesh = ax.pcolormesh(lon_edges, lat_edges, grid, cmap="viridis", vmin=tec_lims[0], vmax=tec_lims[1], shading="flat")

    ax.set_xlabel("Longitude, deg")
    ax.set_ylabel("Latitude, deg")
    plt.colorbar(mesh, ax=ax, orientation="horizontal", shrink=0.7, pad=0.13, label="dTEC, TECU" if kind == "dtec" else "TEC, TECU")

    return mesh

 


def plot_map(grid_file, time, kind="dtec", dtec_lim = 2):
    times, lat_edges, lon_edges, tec, dtec = read_grid(grid_file)
    i = np.argmin(np.abs(times, pd.Timestamp(time, tz = "UTC")))
    cube = dtec if kind == "dtec" else tec
    fig, ax = plt.subplots(figsize=(8, 6))
    draw(ax, cube[i], lat_edges, lon_edges, kind, dtec_lim, np.nanpercentile(tec, [2, 98]))
    ax.set_title(f"{kind.upper() if kind == 'tec' else 'dtec'} | {times[i]:%Y-%m-%d %H:%M} UT")
    plt.show()

 

def make_gif(grid_file, kind, gif_file, dtec_lim=2, sec_per_frame=0.2):
    times, lat_edges, lon_edges, tec, dtec = read_grid(grid_file)
    cube = dtec if kind == "dtec" else tec
    frames_idx = [i for i in range(len(times)) if np.isfinite(cube[i]).any()]

    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
    draw(ax, cube[frames_idx[0]], lat_edges, lon_edges, kind, dtec_lim, np.nanpercentile(tec, [2, 98]))
    frames = []

    for i in frames_idx:
        ax.set_title(f"{'dTEC' if kind == 'dtec' else 'TEC'} | {times[i]:%Y-%m-%d %H:%M} UT")
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(Image.fromarray(rgb).quantize(colors=256, method=Image.Quantize.FASTOCTREE))
    plt.close(fig)
    frames[0].save(gif_file, save_all=True, append_images=frames[1:], loop=0, duration=int(sec_per_frame * 1000))
    return len(frames)

  

def plot_acf_map(corr, lat_lags, lon_lags, lag_min, track_row, save_path):
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.pcolormesh(lon_lags, lat_lags, corr, cmap="seismic", vmin=-1, vmax=1, shading="nearest")
    if len(track_row) and np.isfinite(track_row["lat_lag_cells"].iloc[0]):
        ax.plot(track_row["lon_lag_cells"].iloc[0], track_row["lat_lag_cells"].iloc[0],
                marker="^", color="black", markersize=14, markeredgewidth=2)
        title = f"lag {lag_min:+d} min (peak acf = {track_row['max_acf'].iloc[0]:.2f})"

    else:
        title = f"lag {lag_min:+d} min (no track)"
    ax.set_xlabel("Lon lag, cells", fontweight="bold", fontsize=14)
    ax.set_ylabel("Lat lag, cells", fontweight="bold", fontsize=14)
    ax.set_title(title, fontweight="bold", fontsize=14)
    ax.set_title(title, fontweight="bold", fontsize=14)
    plt.colorbar(im, ax=ax, label="ACF")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
 

def plot_track(track, lat_slope, lon_slope, time_lags, acf_thresh, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.linspace(min(time_lags), max(time_lags), 100)
    nz = track[track["time_lag_min"] !=0]
    used = np.isfinite(nz["max_acf"]) & (nz["max_acf"] > acf_thresh)
    for ax, col, s, name in zip(axes, ["lat_lag_cells", "lon_lag_cells"], [lat_slope, lon_slope], ["Latitude", "Longitude"]):
        ax.scatter(nz["time_lag_min"], nz[col], c=np.where(used, "crimson", "gray"))
        if np.isfinite(s):
            ax.plot(x, s * x, "k-")
        ax.axhline(0, color="0.7")
        ax.axvline(0, color="0.7")
        ax.set_xlabel("Time lag", fontweight="bold", fontsize=14)
        ax.set_ylabel(f"{name}", fontweight="bold", fontsize=14)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)

def plot_statistics(results, save_path=None):
    results = results.assign(month=pd.to_datetime(results["date"]).dt.month,
                             paper_pass = results["paper_pass"].fillna(False).astype(bool))
    events = results[results["paper_pass"]]
    analysed = results[results["coverage"].notna()]
    occ = analysed.pivot_table(index="month", columns="UT", values="paper_pass", aggfunc="mean") * 100

    fig = plt.figure(figsize=(14, 8), layout="constrained")
    fig.suptitle(f"{len(events)} MSTID windows out of {len(analysed)} analysed")

    ax = fig.add_subplot(2, 3, 1)
    im = ax.pcolormesh(np.arange(occ.shape[1] + 1), np.arange(occ.shape[0] + 1), occ.to_numpy(), cmap="Blues", vmin=0)
    ax.set_xticks(np.arange(occ.shape[1]) + 0.5, [f"{int(c):02d}" for c in occ.columns], fontsize=8)
    ax.set_yticks(np.arange(occ.shape[0]) + 0.5, [str(int(m)) for m in occ.index])
    ax.set_xlabel("UT window, h")
    ax.set_ylabel("Month")
    ax.set_title("Occurrence")
    fig.colorbar(im, ax=ax, label="%")

    def hist(n, col, bins, label):
        a = fig.add_subplot(2, 3, n)
        a.hist(events[col].dropna(), bins=bins, color="blue", edgecolor="white")
        a.set_xlabel(label)
        a.set_ylabel("# of windows")
        a.yaxis.set_major_locator(MaxNLocator(integer=True))

    hist(2, "phase_speed", np.arange(0, 300, 20), "Phase speed, m/s")
    ax = fig.add_subplot(2, 3, 3, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    counts, edges = np.histogram(np.deg2rad(events["azimuth_deg"].dropna()), bins=np.deg2rad(np.arange(0, 361, 22.5)))
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color="blue", edgecolor="white")
    ax.set_title("Propagation direction")
    hist(4, "period_min", np.arange(15, 62.5, 2.5), "Period, min")
    hist(5, "wavelength_km", np.arange(0, 600, 20), "Wavelength, km")
    hist(6, "activity_percent", 20, "Activity, %")

    if save_path is not None:
        try:
            fig.savefig(save_path, dpi=120)
        finally:
            plt.close(fig)
