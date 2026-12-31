#!/usr/bin/env bash
# Build a standalone WAV-only FFmpeg. Run from the repo root, using UCRT64 on Windows.
set -euo pipefail
mkdir -p build/audio
cd build/audio
prefix="$PWD/local"
fetch() {
    local file="$1.tar.xz"
    if [[ ! -f "$file" ]]; then
        curl --retry 3 -fLsS "$2" -o "$file"
    fi
    if command -v sha256sum >/dev/null; then
        echo "$3  $file" | sha256sum -c -
    else
        echo "$3  $file" | shasum -a 256 -c -
    fi
    mkdir -p "$1"
    tar xf "$file" --exclude=inst-check-soxr-lsr -C "$1" --strip-components=1
}
fetch soxr https://deb.debian.org/debian/pool/main/libs/libsoxr/libsoxr_0.1.3.orig.tar.xz \
    b111c15fdc8c029989330ff559184198c161100a59312f5dc19ddeb9b5a15889
fetch ffmpeg https://ffmpeg.org/releases/ffmpeg-7.1.3.tar.xz \
    f0bf043299db9e3caacb435a712fc541fbb07df613c4b893e8b77e67baf3adbe

extra=()
if [[ "${MSYSTEM:-}" == UCRT64 ]]; then
    prefix=$(cygpath -m "$prefix")
    extra+=(--extra-ldflags=-static)
fi
cmake -S soxr -B soxr-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTS=OFF -DWITH_OPENMP=OFF -DWITH_LSR_BINDINGS=OFF
cmake --build soxr-build --target install --parallel 3
cd ffmpeg
./configure --disable-autodetect --disable-network --disable-doc --disable-debug \
    --disable-x86asm --disable-everything --disable-ffprobe --disable-ffplay \
    --disable-avdevice --disable-swscale --enable-ffmpeg --enable-libsoxr \
    --extra-libs=-lm --extra-cflags="-I$prefix/include" --extra-ldflags="-L$prefix/lib" "${extra[@]}" \
    --enable-protocol=file,pipe --enable-demuxer=wav --enable-muxer=wav,pcm_f32le,pcm_f64le \
    --enable-decoder=pcm_s16le,pcm_s24le,pcm_s32le,pcm_f32le,pcm_f64le \
    --enable-encoder=pcm_f32le,pcm_f64le --enable-filter=aresample,aformat,anull || {
        tail -50 ffbuild/config.log
        exit 1
    }
make -j3
