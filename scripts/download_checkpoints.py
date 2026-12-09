"""Download pre-trained EfficientNet-Hybrid-FER checkpoints from GitHub Releases."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

RELEASE_BASE_URL = (
    "https://github.com/XLaiHuy/EfficientNet-Hybrid-FER/releases/download/v1.0.0-checkpoints"
)

CHECKPOINTS: dict[str, str] = {
    "best_ck_model_final.pth": "cec26a8fb4e2630e27fac96a957de52715c149dcd2c2b6d0a9c07d1acffe3566",
    "best_hybrid_model_fer2013.pth": "14420e6478e5d47d43915ecccdc653267f63b48592b734d1ff37541d727a5641",
    "best_model_antioverfit.pth": "1eb0a374cfb0c643a5e9c484b75cc86b1e7c5079aab684e0cbbd5538acd89ed2",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    dest_dir = Path(__file__).resolve().parents[1] / "checkpoints"
    dest_dir.mkdir(parents=True, exist_ok=True)

    for filename, expected_sha256 in CHECKPOINTS.items():
        target = dest_dir / filename
        if target.exists() and sha256_file(target) == expected_sha256:
            print(f"[ok] {filename} already present and verified.")
            continue

        url = f"{RELEASE_BASE_URL}/{filename}"
        print(f"[downloading] {url} -> {target}")
        tmp_path = dest_dir / f".{filename}.tmp"
        urllib.request.urlretrieve(url, tmp_path)
        actual_sha256 = sha256_file(tmp_path)
        if actual_sha256 != expected_sha256:
            tmp_path.unlink(missing_ok=True)
            print(
                f"[error] SHA-256 mismatch for {filename}: expected {expected_sha256}, got {actual_sha256}",
                file=sys.stderr,
            )
            return 1
        tmp_path.replace(target)
        print(f"[verified] {filename} ({actual_sha256[:12]}...)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
