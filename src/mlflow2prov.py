"""Run MLflow2PROV (https://github.com/mariusschlegel/mlflow2prov) on an MLflow store -> PROV-JSON.
It needs Python 3.10/3.11 + mlflow<=2.5.0, so it is called as an external command from its own venv."""
import os, shlex, subprocess, warnings
from pathlib import Path

def run(cmd, repo, url, out) -> bool:
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([*shlex.split(str(cmd)), "extract", "--repository_path", str(repo), "--mlflow_url", str(url),
                        "save", "--output", str(out), "--format", "json"], capture_output=True, text=True,
                       env={**os.environ, "MLFLOW_TRACKING_URI": str(url)})   # offline: its fetcher builds its client at start-up and ignores --mlflow_url (defaults to http://localhost:5000); the env var makes it read the local file store
    if r.returncode: warnings.warn(f"mlflow2prov failed ({r.returncode}): {(r.stderr or r.stdout)[-600:]}")
    return r.returncode == 0