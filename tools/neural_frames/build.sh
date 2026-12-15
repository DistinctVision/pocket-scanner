#!/bin/bash
# Build the standalone probe against the same Android runtime as :app.
set -euo pipefail
cache="${1:-$HOME/.cache/pocket-scanner/neural-frames}"
sdk="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
ndk="${ANDROID_NDK_HOME:-$sdk/ndk/28.2.13676358}"
case "$(uname)" in
  Darwin) host=darwin-x86_64 ;;
  Linux) host=linux-x86_64 ;;
  *) echo "Use a macOS or Linux NDK host" >&2; exit 1 ;;
esac
mkdir -p "$cache"
aar="$cache/onnxruntime-android-1.23.2.aar"
if [[ ! -f "$aar" ]]; then
  curl -fLSs --retry 2 -o "$aar.part" \
    https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.23.2/onnxruntime-android-1.23.2.aar
  mv "$aar.part" "$aar"
fi
echo "82048d1f462218adae4ba76477089ab0ba76093d84f733540066db1a8ba6b827  $aar" | shasum -a 256 -c -
unzip -qo "$aar" 'headers/*' 'jni/arm64-v8a/libonnxruntime.so' -d "$cache"
"$ndk/toolchains/llvm/prebuilt/$host/bin/aarch64-linux-android24-clang++" \
  -std=c++17 -O2 -Wall -Wextra -static-libstdc++ -Wl,-z,max-page-size=16384 -s \
  -I"$cache/headers" "$(dirname "$0")/probe.cpp" -L"$cache/jni/arm64-v8a" -lonnxruntime -o "$cache/probe"
