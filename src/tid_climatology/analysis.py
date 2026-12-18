import shutil
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd

from .acf_mstid import TABLE_COLUMNS, detect_mstid_day
from .download_los import LOS_NAME, MadrigalError, download_los, find_los, is_complete
from .plots import plot_statistics
from .tec_gridding import find_grid, grid_day, read_stations

def month_directory(work_dir: Path, day: pd.Timestamp) -> Path:
    return work_dir / f"{day:%Y}" / f"{day:%m}"


def organize_cached_files(work_dir: Path) -> None:
    for path in sorted((work_dir / "grids").glob("los_*_gridded_tec_dtec_*.h5")):
        month = month_directory(work_dir, pd.Timestamp(path.name[4:12]))
        target = month / "grids" / path.name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(path, target)

    for path in sorted((work_dir / "raw_los").rglob("*.h5")):
        match = LOS_NAME.match(path.name)
        if match is None:
            continue
        if not is_complete(path):
            path.unlink()
            continue
        month = month_directory(work_dir, pd.Timestamp(match.group(1)))
        target = month / "raw_los" / path.name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(path, target)


def has_daily_table(path: Path, day: pd.Timestamp, window_h: int) -> bool:
    if not path.is_file():
        return False
    try:
        table = pd.read_csv(path)
    except (OSError, ValueError):
        return False
    return (list(table.columns) == list(TABLE_COLUMNS)
            and table["date"].eq(f"{day:%Y-%m-%d}").all()
            and table["UT"].tolist() == list(range(0, 24, window_h)))


def process_day(day: pd.Timestamp, month: Path, stations: set[str], download: bool,
                delete_raw: bool, diagnostics: bool, grid_options: dict[str, Any],
                detection_options: dict[str, Any], resume: bool) -> str:
    table_path = month / "tables" / f"MSTID_{day:%Y%m%d}.csv"
    if resume and has_daily_table(table_path, day, detection_options.get("window_h", 2)):
        return "resumed, daily table already saved"

    grid_dir = month / "grids"
    raw_dir = month / "raw_los"
    grid_file = find_grid(day, grid_dir)
    if grid_file is None:
        los_file = find_los(day, raw_dir)
        if los_file is not None and not is_complete(los_file):
            los_file.unlink()
            los_file = None
        if los_file is None and download:
            los_file = download_los(day, raw_dir)
            if los_file is not None and not is_complete(los_file):
                los_file.unlink()
                los_file = None
        if los_file is None:
            return "no LOS file"

        print(f"  LOS file: {los_file.name}", flush=True)
        grid_file = grid_day(los_file, grid_dir, stations, **grid_options)
        if delete_raw:
            los_file.unlink()
        if grid_file is None:
            return "no data in area"

    table = detect_mstid_day(grid_file, day, diag_dir=month / "diagnostics" if diagnostics else None,
                             **detection_options)
    with TemporaryDirectory(dir=table_path.parent) as temporary:
        pending = Path(temporary) / table_path.name
        table.to_csv(pending, index=False)
        pending.replace(table_path)
    return f"done, {int(table['paper_pass'].sum())} MSTID windows"


def finish_month(month: Path, day: pd.Timestamp, status: list[tuple[pd.Timestamp, str]]) -> None:
    pd.DataFrame(status, columns=["date", "status"]).to_csv(month / f"status_{day:%Y_%m}.csv", index=False)
    files = sorted((month / "tables").glob("MSTID_*.csv"))
    if files:
        results = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
        results.to_csv(month / f"MSTID_{day:%Y_%m}.csv", index=False)
        try:
            plot_statistics(results, month / "statistics.png")
        except Exception as err:
            print(f"  statistics figure not made: {err}", flush=True)
    print(f"  month {day:%Y-%m} saved: {len(files)} days with results", flush=True)


def run_analysis(start_date: date, end_date: date, work_dir: Path, stations_csv: Path,
                 download: bool = True, delete_raw: bool = False, diagnostics: bool = True,
                 grid_options: dict[str, Any] | None = None,
                 detection_options: dict[str, Any] | None = None, resume: bool = False) -> int:
    """Run the inclusive UTC date range and return 1 if any day fails."""
    if start_date > end_date:
        raise ValueError("Start date must be on or before end date")
    grid_options = grid_options or {}
    # The launcher used these values in place of the detector's defaults.
    detection_options = {
        "acf_lonR": (15, 23), "max_search": 400, "vmax": 300,
        "lon_scale": 1, "r2min": 0.75, "hit_frac": 0.25,
    } | (detection_options or {})

    stations = read_stations(stations_csv)
    organize_cached_files(work_dir)
    dates = pd.date_range(start_date, end_date, freq="D")
    status: list[tuple[pd.Timestamp, str]] = []
    exit_code = 0
    for day in dates:
        month = month_directory(work_dir, day)
        if not status:
            for name in ("raw_los", "grids", "tables", "gifs", "diagnostics"):
                (month / name).mkdir(parents=True, exist_ok=True)

        print(f"{day:%Y-%m-%d}", flush=True)
        stopped = False
        try:
            result = process_day(day, month, stations, download, delete_raw, diagnostics,
                                 grid_options, detection_options, resume)
        except Exception as err:
            result = f"error: {err}"
            exit_code = 1
            stopped = isinstance(err, MadrigalError)
        print(f"  {result}", flush=True)
        status.append((day, result))
        if stopped or day.is_month_end or day == dates[-1]:
            finish_month(month, day, status)
            status.clear()
        if stopped:
            break

    monthly = sorted(work_dir.glob("*/*/MSTID_*_*.csv"))
    results = pd.DataFrame(columns=TABLE_COLUMNS)
    if monthly:
        results = pd.concat([pd.read_csv(path) for path in monthly], ignore_index=True)
    results.to_csv(work_dir / "MSTID_all_days.csv", index=False)
    if not results.empty:
        plot_statistics(results, work_dir / "statistics.png")
    return exit_code
