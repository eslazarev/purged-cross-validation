#!/bin/sh
# Run from any directory. Each optional package gets an isolated environment.
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src"
run() {
    uv run --no-project --isolated --python 3.12 "$@"
}
common() {
    run --with numpy==2.5.3 --with pandas==3.0.6 --with scikit-learn==1.9.1 "$@"
}
windows=examples/validation/windows.py
groups=examples/validation/groups.py
quantowl='quantowl @ git+https://github.com/landtml/quantowl.git@37a17de8f519e7c2dae3d609a3e078c4c83de22e'
timeseries='timeseriescv @ git+https://github.com/sam31415/timeseriescv.git@cb04fb6ea7a0b2c15920ca253f882336fe336ba8'
# BTC results do not depend on synthetic seeds. One seed keeps the CI run short.
case "$#:${1:-}" in
    0:) check=0 ;;
    1:--check-btc-counts) set -- --seeds 1; check=1 ;;
    *) echo "Usage: $0 [--check-btc-counts]" >&2; exit 2 ;;
esac
common python "$windows" "$@"
common --with skfolio==1.16.3 python "$windows" skfolio --check-btc-counts "$@"
common --with timeseriescv==0.2 python "$windows" timeseriescv --check-btc-counts "$@"
common --with "$quantowl" python "$windows" quantowl --check-btc-counts "$@"
common python "$groups"
# CI checks BTC counts and GroupKFold only. The full run also checks the
# timeseriescv Git revision and group splits from QuantOwl, RiskLabAI and mlfinpy.
if [ "$check" -eq 1 ]; then
    exit 0
fi
common --with "$timeseries" python "$windows" timeseriescv-git
common --with "$quantowl" python "$groups" quantowl
run --with RiskLabAI==3.2.0 --with scikit-learn==1.10.0 python "$groups" risklabai
run --with 'mlfinpy[optionals]==0.1.2' --with scikit-learn==1.10.0 python "$groups" mlfinpy
