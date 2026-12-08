"""Print Python and package versions; also save them to results/versions.txt."""
import platform
import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
REQUIREMENTS = LAB.parent / "requirements.txt"


def main():
    lines = [f"Python {platform.python_version()}", f"OS {platform.platform()}"]
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = re.split(r"[=<>~!]", line)[0].strip()
        try:
            lines.append(f"{name}=={version(name)}")
        except PackageNotFoundError:
            lines.append(f"{name}: NOT INSTALLED")

    text = "\n".join(lines) + "\n"
    print(text, end="")
    (LAB / "results").mkdir(exist_ok=True)
    (LAB / "results" / "versions.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
