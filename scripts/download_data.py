"""Download APTOS 2019 Blindness Detection from Kaggle into data/raw/.

Auth: a Kaggle API token in the KAGGLE_API_TOKEN environment variable (create one at
https://www.kaggle.com/settings/api). The script reads it from the environment or,
failing that, from .env. You must accept the competition rules on Kaggle first.

    uv sync --group data
    uv run python scripts/download_data.py            # train.csv only (enough for splits)
    uv run python scripts/download_data.py --images   # all images (train + test), several GB
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

COMPETITION = "aptos2019-blindness-detection"
TOKEN_VAR = "KAGGLE_API_TOKEN"


def load_token(env_file: Path) -> None:
    """Put KAGGLE_API_TOKEN into os.environ from .env if it isn't set already."""
    if os.environ.get(TOKEN_VAR) or not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == TOKEN_VAR:
            os.environ[TOKEN_VAR] = value.strip().strip("'\"")
            return


def kaggle(*args: str) -> None:
    exe = shutil.which("kaggle")
    if exe is None:
        sys.exit("kaggle CLI not found: run `uv sync --group data`")
    subprocess.run([exe, "competitions", "download", COMPETITION, *args], check=True)


def unzip(archive: Path, dest: Path) -> None:
    if archive.exists():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
        archive.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--images", action="store_true", help="download the full archive")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()

    load_token(args.env_file)
    if not os.environ.get(TOKEN_VAR):
        sys.exit(f"{TOKEN_VAR} is not set (environment or {args.env_file})")

    args.out.mkdir(parents=True, exist_ok=True)
    if args.images:
        kaggle("-p", str(args.out))
        unzip(args.out / f"{COMPETITION}.zip", args.out)
    else:
        kaggle("-f", "train.csv", "-p", str(args.out))
        # Kaggle sometimes serves a single file zipped.
        unzip(args.out / "train.csv.zip", args.out)
    print(f"data in {args.out}")


if __name__ == "__main__":
    main()
