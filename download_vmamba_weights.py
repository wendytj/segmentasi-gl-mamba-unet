import argparse
import os
import sys
import urllib.error
import urllib.request
import zipfile

VMAMBA_URLS = [
    "https://github.com/MzeroMiko/VMamba/releases/download/%23v0cls/vssmtiny_dp01_ckpt_epoch_292.pth",
    "https://github.com/MzeroMiko/VMamba/releases/download/%2320240218/vssmtiny_dp01_ckpt_epoch_292.pth",
]
DEFAULT_OUTPUT = os.path.join("weights", "external", "vmamba_tiny_e292.pth")
MIN_VALID_BYTES = 50 * 1024 * 1024  # ~87.4 MB diharapkan (FP32)


def _is_valid_checkpoint(path: str) -> bool:
    if not os.path.isfile(path):
        return False
    if os.path.getsize(path) < MIN_VALID_BYTES:
        return False
    return zipfile.is_zipfile(path)


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100.0, downloaded * 100.0 / total_size)
        dl_mb = downloaded / (1024 * 1024)
        tot_mb = total_size / (1024 * 1024)
        print(f"\r  [>] Mengunduh: {pct:5.1f}% ({dl_mb:.1f}/{tot_mb:.1f} MB)", end="", flush=True)
    else:
        dl_mb = downloaded / (1024 * 1024)
        print(f"\r  [>] Mengunduh: {dl_mb:.1f} MB", end="", flush=True)


def download_vmamba_weights(output_path: str = DEFAULT_OUTPUT, force: bool = False) -> str:
    parent_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(parent_dir, exist_ok=True)

    if not force and _is_valid_checkpoint(output_path):
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"✅ Bobot VMamba-Tiny sudah valid di '{output_path}' ({size_mb:.2f} MB), melewati unduh.")
        return output_path

    tmp_path = output_path + ".tmp"
    errors = []

    for idx, url in enumerate(VMAMBA_URLS, 1):
        print(f"📥 [{idx}/{len(VMAMBA_URLS)}] Mengunduh VMamba-Tiny ImageNet-1K dari:\n    {url}")
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            urllib.request.urlretrieve(url, tmp_path, reporthook=_progress_hook)
            print()

            if not _is_valid_checkpoint(tmp_path):
                size_mb = os.path.getsize(tmp_path) / (1024 * 1024) if os.path.exists(tmp_path) else 0.0
                raise ValueError(
                    f"File hasil unduh tidak valid atau terpotong ({size_mb:.2f} MB; bukan arsip checkpoint PyTorch)."
                )

            os.replace(tmp_path, output_path)
            final_mb = os.path.getsize(output_path) / (1024 * 1024)
            print(f"✅ Unduh & verifikasi selesai: '{output_path}' ({final_mb:.2f} MB)")
            return output_path

        except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError) as exc:
            print()
            errors.append(f"{url} -> {type(exc).__name__}: {exc}")
            print(f"⚠️ Gagal dari URL #{idx}: {exc}")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    err_summary = "\n  - ".join(errors)
    raise RuntimeError(
        f"❌ Gagal mengunduh bobot VMamba-Tiny ke '{output_path}'. Detail:\n  - {err_summary}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Installer bobot pretrained VMamba-Tiny (ImageNet-1K) untuk baseline Swin-UMamba."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT,
        help=f"Path tujuan file checkpoint (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Unduh ulang meskipun file tujuan sudah ada dan valid.",
    )
    args = parser.parse_args()
    download_vmamba_weights(output_path=args.output, force=args.force)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        main()
    except Exception as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
