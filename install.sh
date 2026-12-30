#!/usr/bin/env bash
set -euo pipefail

# Baymax ♥ — One-command installer for Linux (x86_64/arm64) and macOS (Apple Silicon arm64/x86_64)
# Licensed under the Apache License 2.0

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OS="$(uname -s)"
ARCH="$(uname -m)"

echo "=== Baymax ♥ Installer ($OS / $ARCH) ==="

# 1. Find Python 3.12+
PY=""
for cand in python3.12 python3.13 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
        if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
            PY="$(command -v "$cand")"
            break
        fi
    fi
done

if [ -z "$PY" ]; then
    echo "Error: Python 3.12+ is required."
    if [ "$OS" = "Darwin" ]; then
        echo "Install with: brew install python@3.12"
    else
        echo "Install Python 3.12+ via your package manager (e.g. sudo dnf install python3.12 or sudo apt install python3.12)."
    fi
    exit 1
fi
echo "Using Python: $PY ($("$PY" --version))"

# 2. Create virtualenv & install Python package
if command -v uv >/dev/null 2>&1; then
    [ -d "$ROOT/.venv" ] || uv venv --python "$PY" "$ROOT/.venv"
    uv pip install --python "$ROOT/.venv/bin/python" -e "$ROOT"
else
    [ -d "$ROOT/.venv" ] || "$PY" -m venv "$ROOT/.venv"
    "$ROOT/.venv/bin/python" -m pip install --upgrade pip >/dev/null
    "$ROOT/.venv/bin/python" -m pip install -e "$ROOT"
fi

# Optional fast tokenizer for native gateway (best-effort)
"$ROOT/.venv/bin/python" -m pip install --quiet tokenizers >/dev/null 2>&1 || true

# On macOS, ensure llama-server (Metal GPU) is available for downloaded GGUF models
if [ "$OS" = "Darwin" ] && ! command -v llama-server >/dev/null 2>&1 && command -v brew >/dev/null 2>&1; then
    echo "Installing llama.cpp via Homebrew for Metal GPU acceleration..."
    brew install llama.cpp || true
fi

# 3. Build clean-room C11 baymax_engine
if [ -d "$ROOT/native/baymax_engine" ] && command -v make >/dev/null 2>&1; then
    if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ] && command -v clang >/dev/null 2>&1; then
        echo "Building baymax_engine with Apple Silicon Metal (fallback: NEON CPU)..."
        if make -C "$ROOT/native/baymax_engine" METAL=1; then
            echo "Built with Metal GPU backend."
        else
            make -C "$ROOT/native/baymax_engine" || true
        fi
    elif [ "$OS" = "Linux" ] && command -v nvcc >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1; then
        echo "Building baymax_engine with NVIDIA CUDA (fallback: CPU)..."
        if make -C "$ROOT/native/baymax_engine" CUDA=1; then
            echo "Built with CUDA GPU backend."
        else
            make -C "$ROOT/native/baymax_engine" || true
        fi
    elif command -v gcc >/dev/null 2>&1 || command -v clang >/dev/null 2>&1; then
        echo "Building baymax_engine (CPU)..."
        make -C "$ROOT/native/baymax_engine" || true
    fi
    if [ -x "$ROOT/native/baymax_engine/baymax_engine" ]; then
        "$ROOT/native/baymax_engine/baymax_engine" --self-test || true
    fi
fi

# 4. Install global launcher in ~/.local/bin/baymax
mkdir -p "$HOME/.local/bin"
cat > "$HOME/.local/bin/baymax" <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec "$ROOT/.venv/bin/baymax" "\$@"
EOF
chmod +x "$HOME/.local/bin/baymax"

echo ""
"$ROOT/.venv/bin/baymax" hardware || true
echo ""
case ":${PATH}:" in
    *":$HOME/.local/bin:"*) ;;
    *) echo "Add ~/.local/bin to your PATH:  export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
esac
echo "Done! Run 'baymax' to start (first launch runs the 5-step setup wizard)."
