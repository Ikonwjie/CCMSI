import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("BASELINE_DATA_ROOT", ROOT.parent / "dataset")).resolve()
OUTPUT_ROOT = Path(os.environ.get("BASELINE_OUTPUT_ROOT", ROOT / "outputs")).resolve()
SUITE = os.environ.get("BASELINE_SUITE", "long_term")
DIRECTORIES = {name: OUTPUT_ROOT / SUITE for name in ("stability", "reduced_data", "transfer")}
DATASETS = {
    name: {"data_path": str(DATA_ROOT / "ETT-small" / (name + ".csv")),
           "root_path": str(DATA_ROOT), "enc_in": 7, "freq": "t" if "m" in name else "h"}
    for name in ("ETTh1", "ETTh2", "ETTm1", "ETTm2")
}
DATASETS["Weather"] = {"data_path": str(DATA_ROOT / "weather/weather.csv"),
                       "root_path": str(DATA_ROOT), "enc_in": 21, "freq": "t"}


def comparison_config(case):
    return {k: v for k, v in case.items() if k not in ("device", "case_id")}
