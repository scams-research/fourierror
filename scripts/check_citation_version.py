from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def _version(pattern: str, path: Path) -> str:
    match = re.search(pattern, path.read_text(), re.MULTILINE)
    if match is None:
        raise ValueError(f"Could not find version in {path}")
    return match.group(1)


def main() -> int:
    package_version = _version(
        r"^__version__\s*=\s*['\"]([^'\"]+)['\"]",
        ROOT / "fourierror" / "__init__.py",
    )
    citation_version = _version(
        r"^version:\s*['\"]?([^'\"\s]+)",
        ROOT / "CITATION.cff",
    )
    if package_version != citation_version:
        print(
            f"CITATION.cff version {citation_version} does not match "
            f"package version {package_version}.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
