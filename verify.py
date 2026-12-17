"""Run all scripts headlessly and check the recorded SNR and PSNR values."""
from pathlib import Path
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BASELINES = {"55.py": "filters.txt", "75.py": "diffusion.txt"}


def table(text):
    rows = []
    for line in text.splitlines():
        if re.search(r"\|\s*-?\d+\.\d+", line):
            name, snr, psnr = line.split("|")
            rows.append((name.strip(), float(snr), float(psnr)))
    return rows


def main():
    scripts = sorted((ROOT / "src").glob("*/*.py"))
    if len(scripts) != 22:
        raise RuntimeError("Expected 22 project scripts")
    for path in scripts:
        result = subprocess.run([sys.executable, str(path)], capture_output=True,
                                text=True, env=dict(os.environ, MPLBACKEND="Agg"))
        output = result.stdout + result.stderr
        if result.returncode or re.search("error|can't open/read|not found", output, re.I):
            raise RuntimeError(f"{path.name} failed\n{output}")
        if path.name in BASELINES:
            expected = table((ROOT / "results" / BASELINES[path.name]).read_text())
            actual = table(result.stdout)
            if len(actual) != 8 or len(expected) != 8:
                raise RuntimeError(f"Missing metric rows in {path.name}")
            for (method, a, b), (label, x, y) in zip(actual, expected):
                if method != label or max(abs(a-x), abs(b-y)) > 0.051:
                    raise RuntimeError(f"{path.name}: {method} differs from baseline")
        print("OK", path.relative_to(ROOT))
    print("22 scripts completed. 32 metric values matched within 0.05 dB.")


if __name__ == "__main__":
    main()
