#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
python_bin="${CLOUD_PYTHON:-python3.12}"
if ! command -v "$python_bin" >/dev/null 2>&1 && command -v uv >/dev/null 2>&1; then
    uv python install 3.12
    python_bin="$(uv python find 3.12)"
fi
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Select Python 3.12 for this environment"'
install_system_package() {
    if [[ $(id -u) == 0 ]]; then
        apt-get update -qq
        apt-get install -y -qq "$1"
    else
        sudo -n apt-get update -qq
        sudo -n apt-get install -y -qq "$1"
    fi
}
if ! git lfs version >/dev/null 2>&1; then
    install_system_package git-lfs
fi
if ! "$python_bin" -c 'import ctypes; ctypes.CDLL("libgomp.so.1")' >/dev/null 2>&1; then
    install_system_package libgomp1
fi
"$python_bin" -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt -r requirements-cloud.txt
.venv/bin/python -m pip check
git lfs install --local >/dev/null
# Suppress raw authentication diagnostics; never copy credentials into logs.
if ! git lfs pull --include='data/customers_base.csv,data/orders_base.csv,data/labels_base.csv' --exclude='' >/dev/null 2>&1; then
    echo 'Git LFS download failed: check repository/LFS access and setup network policy.' >&2
    exit 1
fi
.venv/bin/python scripts/cloud/check_data.py
# Non-secret defaults; only affect this repository in the hosted checkout.
git config --local user.name 'abacked'
git config --local user.email '138263963+abacked@users.noreply.github.com'
echo 'Setup complete. Run: bash scripts/cloud/test.sh'
