"""Write requirements.txt, the pip route to the same packages uv installs (from uv.lock).

Run after changing the dependencies:  uv run python scripts/make_requirements.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER = """\
# Packages for running Granulo with pip (Python 3.12):  pip install -r requirements.txt
# Made from uv.lock by scripts/make_requirements.py: edit pyproject.toml, not this file.
# The extra index gives the CPU build of PyTorch (no GPU needed, and a much smaller download).
--extra-index-url https://download.pytorch.org/whl/cpu
"""


def main() -> None:
    out = subprocess.run(
        [
            "uv",
            "export",
            "--frozen",
            "--no-hashes",
            "--no-dev",
            "--no-header",
            "--format",
            "requirements-txt",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    lines = [ln for ln in out.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    (ROOT / "requirements.txt").write_text(HEADER + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"requirements.txt: {len(lines)} lines")


if __name__ == "__main__":
    main()
