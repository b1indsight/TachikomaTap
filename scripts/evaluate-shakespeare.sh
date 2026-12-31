#!/bin/sh
# Bootstrap the local model environment and run the full corpus benchmark.
set -eu
cd "$(dirname "$0")/.."
evaluation=crates/tachikoma-mcp/examples/shakespeare/evaluation
export SHAKESPEARE_DATA="${SHAKESPEARE_DATA:-$PWD/target/shakespeare}"
case "$*" in
    --replay)
        exec python3 "$evaluation/replay.py" docs/feature-walkthroughs/shakespeare
        ;;
    "") ;;
    *) echo "Usage: $0 [--replay]" >&2; exit 2 ;;
esac
venv="$SHAKESPEARE_DATA/venv"
if [ ! -x "$venv/bin/python" ]; then
    uv venv --python 3.12 "$venv"
fi
export PYO3_PYTHON="$venv/bin/python"
uv pip install --python "$PYO3_PYTHON" -r "$evaluation/requirements.txt"
export PYTHONDONTWRITEBYTECODE=1
"$PYO3_PYTHON" "$evaluation/prepare.py"

# Embedded CPython needs the virtual environment's packages and shared library.
export PYTHONPATH="$("$PYO3_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
libdir=$("$PYO3_PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
export DYLD_FALLBACK_LIBRARY_PATH="$libdir:${DYLD_FALLBACK_LIBRARY_PATH:-/usr/local/lib:/usr/lib}"
export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec cargo run --release --locked --example shakespeare --features models -- --evaluate
