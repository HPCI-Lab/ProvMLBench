#!/usr/bin/env bash
# usage: ./setup.sh [--m2p] [--dlprov] [--pachyderm]
#  main env  -> .venv (Python 3.11, plain `venv` + pip; needs `python3.11` on PATH)
#  --m2p     -> MLflow2PROV in its own .m2p venv (needs mlflow<=2.5.0, incompatible with the main env's MLflow 3.x)
#  --dlprov  -> DLProv client (dfa-lib-python, installed --no-deps: its metadata pulls a broken dependency)
set -e
PY=${PYTHON:-python3.11}
$PY -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version' || { echo "Python 3.11 required (set PYTHON=/path/to/python3.11)"; exit 1; }
[ -d .venv ] || $PY -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r requirements-extras.txt
for a in "$@"; do case $a in
  --m2p)
    [ -d .m2p_src ] || git clone --depth 1 https://github.com/mariusschlegel/mlflow2prov .m2p_src
    [ -d .m2p ] || $PY -m venv .m2p
    .m2p/bin/python -m pip install --upgrade pip
    .m2p/bin/python -m pip install ./.m2p_src
    .m2p/bin/python -m pip install "setuptools<81"   # mlflow 2.5.0 imports pkg_resources
    SP=$(.m2p/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
    patch -N "$SP/mlflow/utils/search_utils.py" < .m2p_src/patches/mlflow-2.5.0-search_utils.patch || true
    patch -N "$SP/mlflow/store/model_registry/sqlalchemy_store.py" < .m2p_src/patches/mlflow-2.5.0-sqlalchemy_store.patch || true;;
  --dlprov)
    .venv/bin/python -m pip install --no-deps "git+https://github.com/dbpina/dlprov#subdirectory=lib-python";;
esac; done
echo "done. activate with: source .venv/bin/activate"