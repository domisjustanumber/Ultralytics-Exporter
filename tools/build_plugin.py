"""Make the zip of the FreeMoCap plugin, with only what its install and its launch need.

    uv run --no-sync python tools/build_plugin.py temp/plugin.zip

The same files always give the same zip. It prints the SHA-256 and the size for the list file of the plugin.
"""

import argparse
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
# The modules of the exporter that the plugin imports. `tests/test_plugin.py` checks that the list is complete.
SHARED = (
    "__init__.py",
    "export/__init__.py",
    "export/compare.py",
    "export/convert.py",
    "export/graph.py",
    "export/node_order.py",
    "families/__init__.py",
    "families/yolo26_detect/__init__.py",
    "families/yolo26_pose/__init__.py",
    "sidecar/__init__.py",
    "sidecar/build.py",
)


def files(root: Path) -> dict[str, Path]:
    """The path in the zip of each file."""
    plugin, exporter = root / "plugin", root / "ultralytics_exporter"
    (wheel,) = plugin.glob("*.whl")
    own = [plugin / "pyproject.toml", plugin / "uv.lock", plugin / "LICENSE", wheel, *(plugin / "ultralytics_plugin").glob("*.py")]
    found = {path.relative_to(plugin).as_posix(): path for path in own}
    found |= {f"ultralytics_exporter/{name}": exporter / name for name in SHARED if (exporter / name).exists()}
    return dict(sorted(found.items()))


def build(root: Path, target: Path) -> str:
    """Write the zip and return its SHA-256."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in files(root).items():
            # A fixed date, so the zip depends only on the content.
            archive.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), path.read_bytes(), zipfile.ZIP_DEFLATED)
    return hashlib.sha256(target.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("zip", type=Path)
    target = parser.parse_args().zip
    print(f"{build(ROOT, target)}  {target} ({target.stat().st_size} bytes)")
