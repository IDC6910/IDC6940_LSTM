"""Dataset registry + shared configuration for the failure-prediction pipeline.

The minute-level telemetry, labels and masks for each system are saved in
build/<dataset>/ and are read by pipeline.py.

TIMEZONE CONTRACT (read this before touching anything):
  Every timestamp in OpenRCA is expressed in UTC+8.  We therefore:
    * join and window ONLY on raw epoch seconds (offset-free), and
    * render human-readable datetimes with TZ below and nothing else.
  Never call pandas' tz-naive `to_datetime(...)` and read it as local time.
"""
import os
from pathlib import Path
from dataclasses import dataclass
from datetime import timezone, timedelta

TZ = timezone(timedelta(hours=8))          # UTC+8 -- the dataset's clock
MINUTE = 60

OUT_ROOT = Path(__file__).resolve().parent / "build"


@dataclass
class Dataset:
    name: str
    dirname: str                    # the system's folder name in OpenRCA
    day_minutes: int                # minutes of telemetry per recorded day
    lookback: int = 60              # look-back window fed to the sequence models
    blackout: int = 10              # minutes after onset treated as "already failing"
    horizons: tuple = (1, 3, 5, 10, 15, 30)

    @property
    def out(self):        return OUT_ROOT / self.name


# Telecom day folders cover only 00:00-05:59 UTC+8.
BANK = Dataset(name="bank", dirname="Bank", day_minutes=1440)
TELECOM = Dataset(name="telecom", dirname="Telecom", day_minutes=360)

DATASETS = {d.name: d for d in (BANK, TELECOM)}

def get_dataset(name=None):
    name = (name or os.environ.get("OPENRCA_DATASET", "bank")).lower()
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(DATASETS)}")
    return DATASETS[name]
