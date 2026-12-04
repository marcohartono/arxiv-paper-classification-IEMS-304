#!/bin/bash
# Creates .venv in this folder and installs requirements.
# Run from Terminal:  cd "<this folder>" && bash setup_env.sh
set -e
cd "$(dirname "$0")"

PY=python3.12
command -v $PY >/dev/null 2>&1 || PY=python3
echo "Using $($PY --version)"

$PY -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# xgboost on macOS needs the OpenMP runtime
if [[ "$(uname)" == "Darwin" ]] && ! python -c "import xgboost" 2>/dev/null; then
  if command -v brew >/dev/null 2>&1; then
    echo "Installing libomp for xgboost..."
    brew install libomp
  else
    echo "WARNING: xgboost needs libomp. Install Homebrew, then run: brew install libomp"
  fi
fi

python - <<'PY'
import sys, requests, pandas, numpy, scipy, sklearn, xgboost, matplotlib
print("Python", sys.version.split()[0])
for m in (requests, pandas, numpy, scipy, sklearn, xgboost, matplotlib):
    print(f"{m.__name__:12s} {m.__version__}")
PY

# Exact versions for the README
pip freeze > requirements-lock.txt
echo "Done. Activate with:  source .venv/bin/activate"
