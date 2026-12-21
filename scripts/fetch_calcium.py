"""Fetch the xenobot calcium supplement from Europe PMC.

Source: Varley et al. (2025), "Identification of brain-like complex
information architectures in embryonic tissue of Xenopus laevis
organoids", Communicative & Integrative Biology,
DOI 10.1080/19420889.2025.2568307, PMC12520083.
Licence: CC BY-NC (source paper). Raw files land in data/raw/
(gitignored) — they are NOT committed. scripts/generate_v1.py
derives the small aggregate JSON that is committed, with attribution.

Uses only the Python standard library. Idempotent: skips the
download when all 28 series files are already present.

Run:  python scripts/fetch_calcium.py
"""

from __future__ import annotations

import io
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT_DIR = RAW / "calcium_data"
SUPPLEMENT_ZIP_NAME = "KCIB_A_2568307_SM1148.zip"
EXPECTED_SERIES = 28

SUPPLEMENT_URL = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest/"
    "PMC12520083/supplementaryFiles"
)


def existing_series() -> list[Path]:
    if not OUT_DIR.exists():
        return []
    return sorted(OUT_DIR.glob("xenobot_series_*.npz"))


def download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "TraceAtlas/1.0"})
    print(f"downloading {url}")
    with urllib.request.urlopen(req, timeout=180) as response:
        return response.read()


def main() -> None:
    present = existing_series()
    if len(present) >= EXPECTED_SERIES:
        print(f"already fetched: {len(present)} series in {OUT_DIR}")
        return

    RAW.mkdir(parents=True, exist_ok=True)
    outer_bytes = download(SUPPLEMENT_URL)
    print(f"outer archive: {len(outer_bytes) / 1e6:.1f} MB")

    with zipfile.ZipFile(io.BytesIO(outer_bytes)) as outer:
        if SUPPLEMENT_ZIP_NAME not in outer.namelist():
            raise SystemExit(
                f"{SUPPLEMENT_ZIP_NAME} not in archive; "
                f"contents: {outer.namelist()[:10]}")
        inner_bytes = outer.read(SUPPLEMENT_ZIP_NAME)
    print(f"inner archive: {len(inner_bytes) / 1e6:.1f} MB")

    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        if "calcium_data.tar.gz" not in inner.namelist():
            raise SystemExit(
                f"calcium_data.tar.gz not in inner archive; "
                f"contents: {inner.namelist()}")
        tar_bytes = inner.read("calcium_data.tar.gz")

    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        tar.extractall(RAW, filter="data")

    series = existing_series()
    print(f"extracted {len(series)} series to {OUT_DIR}")
    if len(series) != EXPECTED_SERIES:
        raise SystemExit(
            f"expected {EXPECTED_SERIES} series, got {len(series)}")


if __name__ == "__main__":
    main()
