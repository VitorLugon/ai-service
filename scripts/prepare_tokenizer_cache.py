"""Verify or provision the cl100k_base cache before offline tests."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

# URL and expected digest are pinned by tiktoken 0.13.0.
ENCODING_URL = (
    "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
)
ENCODING_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"


def cache_file() -> Path:
    configured = os.environ.get(
        "TIKTOKEN_CACHE_DIR", os.environ.get("DATA_GYM_CACHE_DIR")
    )
    if configured == "":
        raise SystemExit("Set TIKTOKEN_CACHE_DIR to a writable directory.")
    directory = (
        Path(configured)
        if configured
        else Path(tempfile.gettempdir()) / "data-gym-cache"
    )
    # tiktoken uses this SHA-1 as a filename. SHA-256 verifies the file contents.
    name = hashlib.sha1(ENCODING_URL.encode(), usedforsecurity=False).hexdigest()
    return directory / name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--download", action="store_true", help="fetch the public asset"
    )
    source.add_argument("--from-file", type=Path, help="import a pre-fetched asset")
    args = parser.parse_args()
    destination = cache_file()

    if args.from_file:
        data = args.from_file.read_bytes()
    elif destination.is_file() and (
        hashlib.sha256(destination.read_bytes()).hexdigest() == ENCODING_SHA256
    ):
        print("Verified the cl100k_base tokenizer cache.")
        return
    elif args.download:
        with urlopen(ENCODING_URL, timeout=30) as response:
            data = response.read()
    else:
        raise SystemExit(
            "Tokenizer cache missing or invalid. Use --download or --from-file."
        )

    if hashlib.sha256(data).hexdigest() != ENCODING_SHA256:
        raise SystemExit("Tokenizer SHA-256 mismatch. The asset was not installed.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        temporary.write(data)
        temporary_path = Path(temporary.name)
    try:
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    print("Installed the verified cl100k_base tokenizer cache.")


if __name__ == "__main__":
    main()
