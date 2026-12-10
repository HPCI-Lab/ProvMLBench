#!/usr/bin/env bash
# usage: ./setup.sh [--m2p] [--dlprov]
#  main env  -> .venv (python 3.11, from uv.lock);  --m2p -> MLflow2PROV in its own .m2p env (needs mlflow<=2.5.0)
#  --dlprov  -> DLProv client (dfa-lib-python, installed --no-deps: its metadata pulls a broken dependency)
set -e
uv sync --group extras
for a in "$@"; do case $a in
  --m2p)
    [ -d .m2p_src ] || git clone --depth 1 https://github.com/mariusschlegel/mlflow2prov .m2p_src
    uv venv .m2p --python 3.11
    uv pip install --python .m2p/bin/python ./.m2p_src
    uv pip install --python .m2p/bin/python "setuptools<81"   # mlflow 2.5.0 imports pkg_resources (absent in uv venvs / new setuptools)
    SP=$(.m2p/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
    patch -N "$SP/mlflow/utils/search_utils.py" < .m2p_src/patches/mlflow-2.5.0-search_utils.patch || true
    patch -N "$SP/mlflow/store/model_registry/sqlalchemy_store.py" < .m2p_src/patches/mlflow-2.5.0-sqlalchemy_store.patch || true;;
  --dlprov)
    uv pip install --no-deps "git+https://github.com/dbpina/dlprov#subdirectory=lib-python";;
esac; done
echo "done. run with: uv run python main.py ...   (or: source .venv/bin/activate)"