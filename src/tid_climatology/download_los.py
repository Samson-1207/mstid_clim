import re
import tomllib
from http.client import IncompleteRead
from pathlib import Path
from time import sleep
from urllib.error import URLError

import h5py
import pandas as pd

LOS_NAME = re.compile(r"^(?:los_|GNSS_TEC_LOS_)(\d{8})\.(\d{3})\.h5$")


class MadrigalError(RuntimeError):
    pass


def is_complete(path: Path) -> bool:
    try:
        with h5py.File(path, "r"):
            return True
    except OSError:
        return False


def madrigal_identity() -> dict[str, str]:
    path = Path.home() / ".geospacelab" / "config.toml"
    try:
        with path.open("rb") as config:
            datahub = tomllib.load(config)["datahub"]
        data_root = datahub["data_root_dir"]
        identity = {key: datahub["madrigal"][key].strip()
                    for key in ("user_fullname", "user_email", "user_affiliation")}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
        raise MadrigalError(f"Set the GeospaceLAB data directory and Madrigal contact details in {path}") from err
    if not all(identity.values()):
        raise MadrigalError(f"Fill in your name, email and affiliation in {path}")
    if not isinstance(data_root, str) or not data_root or not Path(data_root).is_dir():
        raise MadrigalError(f"Set data_root_dir in {path} to an existing directory")
    return identity


def find_los(date, raw_dir):
    raw_dir = Path(raw_dir)
    t = pd.Timestamp(date).strftime("%Y%m%d")
    files = [p for p in raw_dir.rglob(f"*{t}*.h5") if LOS_NAME.match(p.name)]
    if not files:
        return None
    return max(files, key=lambda p: LOS_NAME.match(p.name).group(2))


def download_los(date, raw_dir):
    raw_dir = Path(raw_dir)
    los_file = find_los(date, raw_dir)
    if los_file is not None:
        return los_file

    identity = madrigal_identity()
    # GeospaceLAB can prompt during import when its configuration is missing.
    try:
        from geospacelab.datahub.sources.madrigal.gnss.tecmap.downloader import Downloader
    except ImportError as err:
        raise MadrigalError(f"GeospaceLAB could not start: {err}") from err

    day = pd.Timestamp(date).to_pydatetime().replace(tzinfo=None)
    network_errors = (URLError, ConnectionError, TimeoutError, IncompleteRead)
    for delay in (60, 300, 900, 0):
        # GeospaceLAB skips existing files, including interrupted transfers.
        for path in raw_dir.rglob(f"GNSS_TEC_LOS_{day:%Y%m%d}.*.h5"):
            if not is_complete(path):
                path.unlink()
        try:
            # GeospaceLAB 0.15 uses the email address as the default affiliation.
            Downloader(day, day, file_type="TEC-LOS", data_file_root_dir=raw_dir, **identity)
            return find_los(date, raw_dir)
        except (*network_errors, ValueError) as err:
            # MadrigalWeb can wrap network errors in ValueError.
            if isinstance(err, ValueError) and not isinstance(err.__context__, network_errors):
                raise
            if not delay:
                raise MadrigalError(f"Madrigal download failed after retries: {err}") from err
            print(f"  Madrigal download failed ({err}), retrying in {delay} seconds", flush=True)
            sleep(delay)
