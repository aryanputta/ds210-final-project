"""Package the checked interim deliverables from an explicit file manifest."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "interim/zip_manifest.txt"
ARCHIVE = ROOT / "interim/CS210_Interim_Submission.zip"


def main() -> None:
    names = [line for line in MANIFEST.read_text().splitlines() if line]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate paths in ZIP manifest")
    with ZipFile(ARCHIVE, "w", compression=ZIP_DEFLATED) as archive:
        for name in names:
            path = ROOT / name
            if not path.is_file() or not path.resolve().is_relative_to(ROOT):
                raise ValueError(f"Missing or unsafe package path: {name}")
            archive.write(path, name)
    print(f"Packaged {len(names)} files: {ARCHIVE}")


if __name__ == "__main__":
    main()
