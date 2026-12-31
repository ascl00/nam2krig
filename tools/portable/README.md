# Portable packages

The [Portable builds workflow](../../.github/workflows/portable.yml) builds
Windows x64, Apple Silicon and Linux x64 archives. A push to main or a manual
run produces test artifacts only. Pushing a version tag such as `v0.1.0`
publishes all three packages, native source archives and SHA-256 checksums
to GitHub Releases after the three package jobs pass. Use a manual run to
verify a candidate before tagging it.

Each job builds the pinned NAM Core renderer and a minimal FFmpeg from
verified source archives. PyInstaller freezes the converter as a directory.
The reference recording is downloaded separately on first use. No NAM inputs
or user directories are packaged.

For a local build follow the commands in the workflow from the repository
root. On Windows use the UCRT64 shell for `bash tools/portable/audio.sh`
and the native Windows Python for `python tools/portable/package.py`.
Keep FFmpeg and the renderer under `_internal/helpers` when moving the app.

The smoke test checks the extracted archive, verifies bundled calibration
assets, invokes the CLI, resamples the packaged probe and runs the bundled
NAM Core on its upstream example model with an empty PATH. Before release,
also test the Windows file picker and drag-and-drop on a machine without a
development environment. Verify a real conversion on a fresh cache, repeat
offline and check that converting the same file again preserves the rig.
