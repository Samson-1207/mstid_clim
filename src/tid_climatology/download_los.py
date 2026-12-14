import re 
from pathlib import Path
import pandas as pd 
from geospacelab.datahub.sources.madrigal.gnss.tecmap.downloader import Downloader

LOS_NAME = re.compile(r"^(?:los_|GNSS_TEC_LOS_)(\d{8})\.(\d{3})\.h5$")


def find_los(date, raw_dir):
    raw_dir = Path(raw_dir)
    t = pd.Timestamp(date).strftime("%Y%m%d")
    files = [p for p in raw_dir.rglob(f"*{t}*.h5") if LOS_NAME.match(p.name)]
    if not files:
        return None
    return max(files, key=lambda p: LOS_NAME.match(p.name).group(2)) 

def download_los(date, raw_dir):
    los_file = find_los(date, raw_dir)
    if los_file is not None:
        return los_file
    day = pd.Timestamp(date).to_pydatetime().replace(tzinfo=None)
    Downloader(day, day, file_type="TEC-LOS", data_file_root_dir = Path(raw_dir))
    return find_los(date, raw_dir)
 