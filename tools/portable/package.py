"""Freeze the installed converter and its two native helpers from the repo root."""
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys

CORE = Path("vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore")
AUDIO = Path("build/audio")
BUNDLE = Path("dist/nam2krig")


def main():
    suffix = ".exe" if os.name == "nt" else ""
    renderer = CORE / "build/tools" / ("Release" if suffix else "") / ("render" + suffix)
    ffmpeg = AUDIO / "ffmpeg" / ("ffmpeg" + suffix)
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir",
        "--noupx", "--name=nam2krig", "--specpath=build", "--paths=.", "--paths=src",
        "--hidden-import=nam2krig.calibration.assets",
        "--add-data", f"{Path('src/nam2krig/calibration/assets').resolve()}:nam2krig/calibration/assets",
        "--add-binary", f"{renderer.resolve()}:helpers",
        "--add-binary", f"{ffmpeg.resolve()}:helpers",
        "tools/portable/launcher.py",
    ], check=True)

    notices = BUNDLE / "licenses"
    notices.mkdir()
    shutil.copyfile("LICENSE", notices / "nam2krig.txt")
    shutil.copyfile(CORE / "LICENSE", notices / "NAM.txt")
    deps = CORE / "Dependencies"
    shutil.copyfile(deps / "AudioDSPTools/LICENSE", notices / "AudioDSPTools.txt")
    for path in (deps / "eigen").glob("COPYING*"):
        shutil.copyfile(path, notices / ("Eigen-" + path.name))
    # The single-header distribution includes the copyright and SPDX notice.
    shutil.copyfile(deps / "nlohmann/json.hpp", notices / "json.hpp")
    shutil.copyfile(AUDIO / "ffmpeg/COPYING.LGPLv2.1", notices / "ffmpeg.txt")
    shutil.copyfile(AUDIO / "soxr/COPYING.LGPL", notices / "soxr.txt")
    shutil.copyfile(AUDIO / "soxr/LICENCE", notices / "soxr-notices.txt")
    license_dir = Path(sys.base_prefix) if os.name == "nt" else Path(os.__file__).parent
    shutil.copyfile(license_dir / "LICENSE.txt", notices / "Python.txt")
    for name in ("numpy", "certifi"):
        dist = importlib.metadata.distribution(name)
        directory = next(f.parts[0] for f in dist.files if f.parts[0].endswith(".dist-info"))
        shutil.copytree(dist.locate_file(directory) / "licenses", notices / name)
    shutil.copyfile("tools/portable/USAGE.txt", BUNDLE / "READ ME.txt")


if __name__ == "__main__":
    main()
