"""Read temporary source charts with the Windows OCR engine."""

import json
import os
from pathlib import Path
import subprocess


OCR_SCRIPT = Path(__file__).with_name("economic_ocr.ps1")


def read_ocr(paths, directory):
    listing = directory / "images.txt"
    listing.write_text("\n".join(str(path) for path in paths), encoding="utf-8-sig")
    env = {**os.environ, "BILIECO_OCR": str(OCR_SCRIPT), "BILIECO_IMAGES": str(listing)}
    command = "& ([scriptblock]::Create([IO.File]::ReadAllText($env:BILIECO_OCR))) $env:BILIECO_IMAGES"
    result = subprocess.run(["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command],
                            env=env, capture_output=True, check=True, timeout=100)
    lines = result.stdout.decode("utf-8-sig").splitlines()
    if len(lines) != len(paths):
        raise ValueError("OCR 返回图表数量不符")
    return [json.loads(line) for line in lines]
