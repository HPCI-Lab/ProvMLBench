"""Check what a tool actually wrote: W3C PROV-JSON, RO-Crate, OpenLineage. Result per standard: True / "partial" / False."""
import json
from pathlib import Path

PROV_REL = {"used", "wasGeneratedBy", "wasDerivedFrom", "wasAssociatedWith", "wasAttributedTo", "wasInformedBy",
            "wasInfluencedBy", "actedOnBehalfOf", "specializationOf", "alternateOf", "hadMember",
            "wasStartedBy", "wasEndedBy", "wasInvalidatedBy"}
PROV_NODES = {"entity", "activity", "agent"}
EXT = {".json", ".jsonl", ".ndjson", ".jsonld", ".dat"}
MAX_BYTES = 20_000_000

def _docs(f):
    try: txt = f.read_text(errors="ignore")
    except Exception: return
    try: yield json.loads(txt); return
    except Exception: pass
    for l in txt.splitlines():       # JSON-lines fallback
        try: yield json.loads(l)
        except Exception: pass

def _prov(d):  # 2 = valid PROV-JSON with relations, 1 = PROV-like nodes only / failed strict parse
    if not isinstance(d, dict) or not set(d) & PROV_NODES: return 0
    if set(d) - PROV_NODES - PROV_REL - {"prefix", "bundle"}: return 0
    if not set(d) & PROV_REL: return 1
    try:
        from prov.model import ProvDocument
        ProvDocument.deserialize(content=json.dumps(d))   # strict check when `pip install prov` is present
    except ImportError: pass
    except Exception: return 1
    return 2

def _ol(d):  # OpenLineage RunEvent: eventTime, run.runId, job.namespace/name, producer, schemaURL
    if isinstance(d, list): return max([_ol(x) for x in d] or [0])
    if not isinstance(d, dict) or not isinstance(d.get("run"), dict) or not isinstance(d.get("job"), dict): return 0
    ok = all([d.get("eventTime"), d["run"].get("runId"), d["job"].get("namespace"), d["job"].get("name"),
              d.get("producer"), "openlineage" in str(d.get("schemaURL", "")).lower()])
    return 2 if ok else 1

def _crate(d):  # RO-Crate: context + root Dataset "./" + metadata descriptor
    g = d.get("@graph") if isinstance(d, dict) else None
    if not isinstance(g, list): return 0
    if "w3id.org/ro/crate" not in json.dumps(d.get("@context", "")): return 1
    n = [x for x in g if isinstance(x, dict)]
    root = any(x.get("@id") == "./" and "Dataset" in str(x.get("@type")) for x in n)
    desc = any(str(x.get("@id", "")).startswith("ro-crate-metadata") and x.get("about") for x in n)
    return 2 if root and desc else 1

def scan(paths, limit=3000):
    """-> ({standard: {"value": True|"partial"|False, "file": best evidence file}}, n_files_scanned)"""
    best, n = {k: (0, None) for k in ("w3c_prov", "ro_crate", "openlineage")}, 0
    for p in map(Path, paths):
        if not p.exists(): continue
        for f in ([p] if p.is_file() else p.rglob("*")):
            if f.suffix.lower() not in EXT or not f.is_file() or f.stat().st_size > MAX_BYTES: continue
            n += 1
            if n > limit: break
            for d in _docs(f):
                c = _crate(d)
                for k, sc in (("w3c_prov", _prov(d)), ("openlineage", _ol(d)), ("ro_crate", c if c == 2 or f.name.startswith("ro-crate-metadata") else 0)):
                    if sc > best[k][0]: best[k] = (sc, str(f))
    return {k: {"value": {2: True, 1: "partial", 0: False}[v[0]], "file": v[1]} for k, v in best.items()}, n

def check(paths, limit=3000):
    r, n = scan(paths, limit)
    return {**{k: v["value"] for k, v in r.items()}, "compliance_files_scanned": n}
