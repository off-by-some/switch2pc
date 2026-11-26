#!/usr/bin/env bash
# On both architectures run the complete ARM64 CTest inventory. On x86-64
# CMake supplies the upstream qemu-user emulator for these executables.
set -euo pipefail
case "$(uname -m)" in
    aarch64) build=build/host ;;
    x86_64) build=build/aarch64 ;;
    *) echo 'Unsupported test architecture' >&2; exit 1 ;;
esac
exec ctest --test-dir "$build" --output-on-failure --no-tests=error --timeout 120 "$@"
