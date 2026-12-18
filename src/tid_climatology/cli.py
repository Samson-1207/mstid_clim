import argparse
from datetime import date
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the MSTID climatology analysis for an inclusive UTC date range.",
    )
    parser.add_argument(
        "--start-date", required=True, type=date.fromisoformat, metavar="YYYY-MM-DD"
    )
    parser.add_argument(
        "--end-date", required=True, type=date.fromisoformat, metavar="YYYY-MM-DD"
    )
    parser.add_argument(
        "--stations-csv", required=True, type=Path, help="CSV with a station column"
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("mstid_data"),
        help="Data and output directory (default: mstid_data)",
    )
    parser.add_argument(
        "--no-download",
        dest="download",
        action="store_false",
        help="Use cached grids and LOS files only",
    )
    parser.add_argument(
        "--delete-raw", action="store_true", help="Delete LOS files after gridding"
    )
    parser.add_argument(
        "--no-diagnostics",
        dest="diagnostics",
        action="store_false",
        help="Skip per-window diagnostic plots and peak tracks",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Skip dates with complete daily tables"
    )
    args = parser.parse_args(argv)
    if args.start_date > args.end_date:
        parser.error("--start-date must be on or before --end-date")

    import matplotlib

    matplotlib.use("Agg")
    from .analysis import run_analysis

    return run_analysis(
        args.start_date,
        args.end_date,
        args.work_dir,
        args.stations_csv,
        download=args.download,
        delete_raw=args.delete_raw,
        diagnostics=args.diagnostics,
        resume=args.resume,
    )


if __name__ == "__main__":
    raise SystemExit(main())
