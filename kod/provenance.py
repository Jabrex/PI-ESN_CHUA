"""Self-describing outputs: a JSON manifest next to every generated artifact.

The second external review (2026-10-07) found that the commands producing the
WP2 artifacts were documented, but nothing stored with an output said which
parameters, initial condition and code version had made it. The package is
not a git repository, so "which code" is answered by content:
`code_version()` hashes every top-level (non-test) module of the package and
also reports a per-file hash, so a reader can see WHICH module changed
between two outputs.

    write_manifest("chua_trajectory.csv", ...)   -> chua_trajectory.csv.meta.json
    write_manifest("chua_figures", ...)          -> chua_figures/<script>.manifest.json
    start_run / finish_run                       -> <results>.meta.json, one entry per
                                                    invocation (a --resume appends)
    refuse_existing_output / refuse_frozen_output -> every generator, before it computes
                                                    (step 18, 2026-10-17: no output is
                                                    written over; frozen records never)

The code hash is a PACKAGE SNAPSHOT, not the minimal dependency set of one
output: editing `analysis.py` changes the hash in a trajectory CSV's
manifest even though the trajectory does not depend on it. That is the
intended reading -- "which snapshot of the package made this" -- and the
per-file hashes answer the narrower question: diff the `files` dicts of two
manifests to see whether a module that matters changed. Paths are recorded
as given on the command line, so run the generators from `chua_piesn_code/`
with the relative paths of the README to keep the manifests portable.
"""
from __future__ import annotations
import datetime
import csv
import hashlib
import json
import math
import os
import platform
import re
import sys

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
CANONICAL_INDEX = os.path.join(PACKAGE_DIR, "ip3_review_2026-10-13", "canonical_index.csv")
CODE_SUBPACKAGES = ("DCSK",)
RESULTS_DIRNAME = "sonuclar"
_WORK_PACKAGE = re.compile(r"IP(\d+)", re.IGNORECASE)


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_version(package_dir: str = PACKAGE_DIR) -> dict:
    """SHA-256 over the top-level and receiver *.py files (sorted, name and
    bytes both hashed), plus a 16-hex-digit hash per file."""
    total = hashlib.sha256()
    files = {}
    names = [f for f in os.listdir(package_dir) if f.endswith(".py")]
    for sub in CODE_SUBPACKAGES:
        sub_dir = os.path.join(package_dir, sub)
        if os.path.isdir(sub_dir):
            names.extend(f"{sub}/{f}" for f in os.listdir(sub_dir) if f.endswith(".py"))
    for name in sorted(names):
        with open(os.path.join(package_dir, name), "rb") as fh:
            data = fh.read()
        files[name] = hashlib.sha256(data).hexdigest()[:16]
        total.update(name.encode("utf-8") + b"\0" + data + b"\0")
    return {"code_sha256": total.hexdigest(), "files": files}


def versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "pandas", "torch", "matplotlib", "joblib"):
        m = sys.modules.get(mod)
        if m is not None:
            out[mod] = getattr(m, "__version__", "?")
    return out


def params_dict(p) -> dict:
    """ChuaParams -> plain dict (exact floats; JSON round-trips them)."""
    return {"alpha": float(p.alpha), "beta": float(p.beta), "m0": float(p.m0), "m1": float(p.m1)}


def _jsonable(x):
    if hasattr(x, "tolist"):                       # numpy scalars and arrays
        return x.tolist()
    if isinstance(x, (set, tuple)):
        return list(x)
    return str(x)


def json_safe(obj):
    """A copy of `obj` that strict JSON (RFC 8259) accepts: NaN and +-Inf
    become None (null) at any depth -- dicts, lists, tuples, numpy scalars
    and arrays -- and numpy scalars become Python scalars; everything else is
    returned as it is. json.dump's default writes the non-standard tokens
    NaN / Infinity, which strict parsers reject (external review 2026-10-13,
    item 5c: `matched_cost_frac_not_worse` in defense_paragraph.json; moved
    here from analysis.py for item K8, 2026-10-14, so that every manifest is
    written strictly). The input keeps its NaN; only the copy is sanitized.
    numpy is looked up, not imported: without it no numpy object exists, and
    importing it here would put it into `versions()` of a script that never
    used it."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    np = sys.modules.get("numpy")
    if np is not None:
        if isinstance(obj, np.ndarray):
            return [json_safe(v) for v in obj.tolist()]
        if isinstance(obj, np.generic):
            obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _dump(path: str, obj: dict) -> None:
    """Strict JSON since 2026-10-14 (review item K8): NaN and +-Inf become
    null at any depth (`json_safe`), and allow_nan=False makes anything that
    slips through `default` raise -- before the file is opened, so a failure
    never leaves a truncated manifest. For NaN-free content the bytes are
    those json.dump wrote before (indent=2 keeps the same encoder). Reading
    stays tolerant: `read_manifest`."""
    text = json.dumps(json_safe(obj), indent=2, default=_jsonable, allow_nan=False)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.write("\n")


def manifest(script: str, argv, params: dict | None = None, **extra) -> dict:
    return {"created": _now(), "script": script,
            "argv": list(sys.argv[1:] if argv is None else argv),
            "params": params or {}, **extra,
            "versions": versions(), "platform": platform.platform(), **code_version()}


def manifest_path(target: str, script: str) -> str:
    if os.path.isdir(target):
        return os.path.join(target, f"{os.path.splitext(os.path.basename(script))[0]}.manifest.json")
    return f"{target}.meta.json"


def write_manifest(target: str, script: str, argv, params: dict | None = None, **extra) -> str:
    """`target` a file -> `<file>.meta.json`; a directory ->
    `<dir>/<script stem>.manifest.json` (several scripts may write into one
    directory). Returns the manifest path."""
    path = manifest_path(target, script)
    _dump(path, manifest(script, argv, params, **extra))
    return path


def read_manifest(target: str, script: str | None = None) -> dict | None:
    """The manifest of `target`, or None. Tolerant on purpose: a manifest
    written before 2026-10-14 may carry NaN, which json.load accepts; only
    writing is strict (`_dump`, review item K8)."""
    path = manifest_path(target, script or "")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def start_run(target: str, script: str, argv, header: dict, resume: bool, **run) -> str:
    """Results-file manifest kept across invocations: a fresh run rewrites it,
    a --resume appends a run entry, so a file assembled by several code
    versions says so. `finish_run` completes the last entry."""
    path = f"{target}.meta.json"
    m = None
    if resume and os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                m = json.load(fh)
        except (OSError, ValueError):
            m = None
    if m is None:
        m = {"created": _now(), "script": script, **header, "runs": []}
    m["runs"].append({"started": _now(), "finished": None,
                      "argv": list(sys.argv[1:] if argv is None else argv), "resume": bool(resume),
                      **run, "versions": versions(), "platform": platform.platform(), **code_version()})
    _dump(path, m)
    return path


def finish_run(target: str, **fields) -> None:
    path = f"{target}.meta.json"
    with open(path, encoding="utf-8") as fh:
        m = json.load(fh)
    m["runs"][-1].update(finished=_now(), **fields)
    _dump(path, m)


# ------------------------------------------------ output guard (step 18) --

def _with_sidecars(paths) -> list[str]:
    """Each path, then its manifest and its checkpoint tmp, without repeats."""
    out: list[str] = []
    for p in paths:
        for q in (p, f"{p}.meta.json", f"{p}.tmp"):
            if q not in out:
                out.append(q)
    return out


def refuse_existing_output(*paths: str, resume: bool | None = None, what: str = "--out",
                           script: str = "", why: str = "") -> None:
    """Refuse a run that would write over an existing output: SystemExit
    naming every one of `paths`, `<path>.meta.json` and `<path>.tmp` that
    exists (a manifest or a checkpoint tmp without its file is what a killed
    run leaves; it counts). Every generator calls it right after parsing its
    arguments, for every path it will write, before it computes anything and
    before a manifest is touched (pre-WP4 cleanup, step 18, 2026-10-17,
    finding D3: until then only run_experiment.py refused, and every
    validator's default --out was a frozen WP3 file). The defaults stay the
    frozen names, so a bare command now stops here and a new run takes a new
    name. There is deliberately no --overwrite.

    `resume`: None for a script without --resume (a new name is the only way
    on); False when the script has --resume and it was not given (the
    message offers it); True skips the check (--resume continues the file).
    `what` names the option in the message, `why` says what the run would do."""
    if resume:
        return
    present = [q for q in _with_sidecars(paths) if os.path.exists(q)]
    if not present:
        return
    how = (f"pass --resume to continue that file, or choose a new {what}" if resume is False
           else f"choose a new {what}")
    why = why or f"this run would replace {'it' if len(present) == 1 else 'them'}"
    raise SystemExit(f"[{script or 'provenance'}] refusing to write over {', '.join(present)}: "
                     f"{why}. To go on, {how} (frozen outputs are records; a new run takes a new name)")


def _resolved(path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def frozen_outputs(index: str | None = None) -> dict[str, tuple[str, str]]:
    """The canonical index's rows (review item 3), keyed by resolved,
    case-normalized absolute path -> (row path, status). Row paths are
    relative to the package root, the folder above the index's folder; a row
    ending in "/" is a folder. {} when the index file is absent: a copy of
    the package without the review folder still runs."""
    index = CANONICAL_INDEX if index is None else index
    if not os.path.exists(index):
        return {}
    root = os.path.dirname(os.path.dirname(os.path.abspath(index)))
    with open(index, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {_resolved(os.path.join(root, r["path"])): (r["path"], r["status"]) for r in rows}


def refuse_frozen_output(*paths: str, what: str = "--out", script: str = "",
                         index: str | None = None) -> None:
    """Refuse an output path that IS a frozen record: a row of
    ip3_review_2026-10-13/canonical_index.csv, whatever its status (every row
    is a record), or a path inside a folder row -- each path with its
    .meta.json and .tmp, compared after resolving (absolute, normalized,
    case-insensitive on Windows). Unlike `refuse_existing_output` this holds
    with --resume too, so `run_experiment.py --resume --out
    results_full_v2.csv` can never append to the canonical grid (step 18,
    2026-10-17, D3b). Silent when the index file is absent."""
    index = CANONICAL_INDEX if index is None else index
    rows = frozen_outputs(index)
    if not rows:
        return
    folders = {k: v for k, v in rows.items() if v[0].endswith("/")}
    hits = []
    for q in _with_sidecars(paths):
        r = _resolved(q)
        row = rows.get(r) or next((v for k, v in folders.items() if r.startswith(k + os.sep)), None)
        if row is not None:
            hits.append(f"{q} (row {row[0]}, {row[1]})")
    if hits:
        raise SystemExit(f"[{script or 'provenance'}] refusing {what} {', '.join(hits)}: a frozen record "
                         f"listed in {index}; --resume does not lift this. Write to a new name")

def _work_package_dir(script_file: str) -> str | None:
    """Find the IPn ancestor of a script, if present."""
    d = os.path.dirname(os.path.abspath(script_file))
    while True:
        parent, name = os.path.split(d)
        if _WORK_PACKAGE.fullmatch(name):
            return d
        if parent == d:
            return None
        d = parent


def results_dir(script_file: str, ip: int | None = None) -> str:
    """Return the work package's sonuclar directory, or the standalone fallback.

    An explicit ip selects a sibling work package when the script is in an IP
    tree. Outside that tree the fallback is sonuclar next to PACKAGE_DIR.
    """
    d = _work_package_dir(script_file)
    if d is None:
        return os.path.join(os.path.dirname(PACKAGE_DIR), RESULTS_DIRNAME)
    parent, name = os.path.split(d)
    if ip is not None and int(ip) != int(name[2:]):
        d = os.path.join(parent, f"IP{int(ip)}")
        if not os.path.isdir(d):
            raise SystemExit(f"[provenance] --ip {ip}: there is no work-package folder {d}")
    return os.path.join(d, RESULTS_DIRNAME)


def results_path(path: str, script_file: str, ip: int | None = None) -> str:
    """Keep absolute paths; route relative IP outputs under sonuclar.

    Standalone scripts keep relative paths relative to the working directory.
    """
    if os.path.isabs(path) or _work_package_dir(script_file) is None:
        return path
    base = results_dir(script_file, ip)
    os.makedirs(base, exist_ok=True)
    return os.path.normpath(os.path.join(base, path))


def input_path(path: str, script_file: str, ip: int | None = None) -> str:
    """An input file named on the command line: absolute as given; else the
    file under `results_dir`; else the one work package whose sonuclar/ has
    it (analysis.py reads WP3's grid from WP5); else the path as given.
    Standalone scripts keep relative paths relative to the working directory."""
    if os.path.isabs(path) or _work_package_dir(script_file) is None:
        return path
    base = results_dir(script_file, ip)
    own = os.path.normpath(os.path.join(base, path))
    if os.path.exists(own):
        return own
    package = os.path.dirname(base)
    if os.path.basename(base) == RESULTS_DIRNAME and _WORK_PACKAGE.fullmatch(os.path.basename(package)):
        root = os.path.dirname(package)
        hits = [p for p in (os.path.normpath(os.path.join(root, d, RESULTS_DIRNAME, path))
                            for d in sorted(os.listdir(root)) if _WORK_PACKAGE.fullmatch(d))
                if os.path.exists(p)]
        if len(hits) > 1:
            raise SystemExit(f"[provenance] {path} exists in several work packages ({', '.join(hits)}); "
                             "name one with an absolute path")
        if hits:
            return hits[0]
    return path
