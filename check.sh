#!/usr/bin/env bash
# Helios check: format, lint, tests. Prints CHECK PASSED on success.
# Runs in WSL/Linux and in Git Bash on Windows.
set -euo pipefail
cd "$(dirname "$0")"

# Git Bash puts coreutils `link` ahead of MSVC link.exe on PATH; point cargo at the real one.
if [[ "$(uname -s)" == MINGW* || "$(uname -s)" == MSYS* ]]; then
    vswhere="/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe"
    linker=$("$vswhere" -latest -find 'VC\Tools\MSVC\*\bin\Hostx64\x64\link.exe' | head -1 | tr -d '\r')
    export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER="$linker"
fi

cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
echo "CHECK PASSED"
