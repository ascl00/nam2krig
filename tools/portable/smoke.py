"""Exercise the extracted distribution, with no developer tools on PATH."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore"


def main():
    folder = Path(sys.argv[1]).resolve()
    suffix = ".exe" if os.name == "nt" else ""
    exe = folder / ("nam2krig" + suffix)
    helpers = folder / "_internal/helpers"
    assets = folder / "_internal/nam2krig/calibration/assets"
    for source in (ROOT / "src/nam2krig/calibration/assets").iterdir():
        if source.suffix in {".json", ".kpreset", ".wav"}:
            # A Windows checkout and its bundle can both contain the same CRLF damage.
            path = source.relative_to(ROOT).as_posix()
            original = subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=ROOT)
            assert original == (assets / source.name).read_bytes(), f"Changed asset: {path}"
    if os.name == "nt":
        assert list((folder / "_internal").rglob("_tkinter*.pyd")), "Missing Windows file picker"
    with tempfile.TemporaryDirectory(prefix="NAM test ") as tmp:
        def run(*args):
            return subprocess.run(args, cwd=tmp, env=dict(os.environ, PATH=""),
                                  check=True, stdout=subprocess.PIPE).stdout

        assert b"--nam" in run(exe, "--help")
        ffmpeg = helpers / ("ffmpeg" + suffix)
        run(ffmpeg, "-v", "error", "-i", assets / "probe.wav", "-af",
            "aresample=resampler=soxr:precision=28", "-ar", "48000", "-ac", "1",
            "-c:a", "pcm_f32le", "test input.wav")
        run(helpers / ("render" + suffix), CORE / "example_models/lstm.nam",
            "test input.wav", "rendered.wav")
        samples = run(ffmpeg, "-v", "error", "-i", "rendered.wav",
                      "-ar", "44100", "-ac", "1", "-f", "f64le", "-")
        assert len(samples) > 44100 * 8 and any(samples)
        print("Portable CLI, assets, resampler and NAM renderer verified.")


if __name__ == "__main__":
    main()
