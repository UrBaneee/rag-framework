"""Development and public entry points never touch eval/sealed (V2 handoff 4.7, R4b).

The real CLIs run inside a synthetic checkout built under ``tmp_path``, with a
synthetic ``eval/sealed`` full of marker strings. Two independent detectors:

* a Python tripwire that patches ``os.stat``/``lstat``/``open``/... so that any
  access to the synthetic sealed tree, even a stat, is logged and raises (the
  log fails the test even if the code swallows the exception);
* where ``sandbox-exec`` exists (macOS), a kernel-level deny on the same tree,
  which also covers child processes and C extensions.

The formal modes are run under the same detectors as positive controls: they
must trip, otherwise the detectors prove nothing. No real sealed path is named
for reading, listing or hashing anywhere in this file.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from rag.eval import split_guard as sg

_ROOT = Path(__file__).resolve().parents[1]
_ES_REL = Path("eval/fixtures/event_script")
MARKER = "SEALEDMARKER"

TRIPWIRE = '''
import builtins, io, os, runpy, sys
ROOT = os.environ["TRIPWIRE_ROOT"].casefold()
LOG = os.environ["TRIPWIRE_LOG"]
_open = io.open

def _check(op, arg):
    if not isinstance(arg, (str, bytes, os.PathLike)):
        return
    p = os.path.abspath(os.fsdecode(arg)).casefold()
    if p == ROOT or p.startswith(ROOT + os.sep):
        with _open(LOG, "a") as f:
            f.write(op + "\\n")
        raise AssertionError("TRIPWIRE " + op)

def _wrap(mod, name):
    real = getattr(mod, name)
    def guarded(*args, **kwargs):
        for a in args[:2]:
            _check(name, a)
        return real(*args, **kwargs)
    setattr(mod, name, guarded)

for _n in ("stat", "lstat", "open", "listdir", "scandir", "readlink", "access", "chdir", "mkdir",
           "rmdir", "remove", "unlink", "rename", "replace", "chmod", "utime", "symlink", "link"):
    _wrap(os, _n)
_wrap(io, "open")
builtins.open = io.open
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
'''

STUB_RENDERER = '''
from pathlib import Path

def load_frozen_events():
    raise RuntimeError("not replaced")

def generate_sales():
    out = Path("data/demo")
    out.mkdir(parents=True, exist_ok=True)
    (out / "sales_data.csv").write_text("date,revenue\\n2023-01-01,%d\\n" % len(load_frozen_events()))
'''


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args],
        check=True, capture_output=True,
    )


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A minimal checkout: the real tool code, the public script, a synthetic sealed tree."""
    root = tmp_path.resolve() / "checkout"
    public = sg.EVENT_SCRIPT_PATH.name
    for rel in ("rag/__init__.py", "rag/eval/__init__.py", "rag/eval/split_guard.py",
                *(str(_ES_REL / n) for n in ("render_v2.py", "verify.py", "v2_checks.py",
                                             public, "event_script.manifest.json"))):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / rel, root / rel)

    # the v1 tag that verify compares against: the public v1 events without the v2-added fields
    script = root / _ES_REL / public
    current, doc = sg.load_event_script_source(reason="test: build a synthetic checkout from the public script")
    v1 = [{k: v for k, v in e.items() if k not in ("batch", "exposed", "h2_probes")}
          for e in doc["events"] if e.get("batch") == "v1"]
    script.write_text(yaml.safe_dump({"events": v1}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "--", str(_ES_REL / public))
    _git(root, "commit", "-qm", "v1")
    _git(root, "tag", "event-script-v1")
    script.write_text(current, encoding="utf-8")

    sealed = root / "eval" / "sealed"
    (sealed / "corpus").mkdir(parents=True)
    (sealed / "event_script_v2_test.yaml").write_text(
        f"events:\n- {{event_id: {MARKER}-ID, split: test, probe_queries: [{MARKER} q]}}\n", encoding="utf-8")
    (sealed / "slot_plan.yaml").write_text(f"slots: {{{MARKER}: {{}}}}\n", encoding="utf-8")
    (sealed / "RECEIPT.json").write_text(f'{{"note": "{MARKER}"}}\n', encoding="utf-8")
    (sealed / "rows.csv").write_text(f"date,revenue\n{MARKER},1\n", encoding="utf-8")
    (root / "stub").mkdir()
    (root / "stub" / "generate_demo_data.py").write_text(STUB_RENDERER, encoding="utf-8")
    return root


def _env(tmp_path: Path, checkout: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.endswith(("_API_KEY", "_TOKEN"))}
    env.update(TRIPWIRE_ROOT=str(checkout / "eval" / "sealed"), TRIPWIRE_LOG=str(tmp_path / "trip.log"),
               PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    return env


def _run(tmp_path: Path, checkout: Path, argv: list[str], *, sandbox: bool = False):
    """Run ``argv`` (script path + args) under one detector. Returns (result, tripwire log)."""
    wire = tmp_path / "tripwire.py"
    wire.write_text(TRIPWIRE, encoding="utf-8")
    log = tmp_path / "trip.log"
    log.unlink(missing_ok=True)
    if sandbox:
        profile = f'(version 1)(allow default)(deny file* (subpath "{checkout / "eval" / "sealed"}"))'
        cmd = ["sandbox-exec", "-p", profile, sys.executable, *argv]
    else:
        cmd = [sys.executable, str(wire), *argv]
    res = subprocess.run(cmd, cwd=checkout, env=_env(tmp_path, checkout), capture_output=True, text=True)
    return res, log.read_text() if log.is_file() else ""


def _sandbox_available() -> bool:
    if shutil.which("sandbox-exec") is None:
        return False
    return subprocess.run(["sandbox-exec", "-p", "(version 1)(allow default)", "/usr/bin/true"],
                          capture_output=True).returncode == 0


DETECTORS = [
    pytest.param(False, id="tripwire"),
    pytest.param(True, id="sandbox", marks=pytest.mark.skipif(not _sandbox_available(), reason="no sandbox-exec")),
]


def _assert_no_leak(res, *dirs: Path) -> None:
    for text in (res.stdout, res.stderr):
        assert MARKER not in text
        assert "TRIPWIRE" not in text and "Operation not permitted" not in text
    for d in dirs:
        for f in d.rglob("*") if d.exists() else ():
            if f.is_file():
                assert MARKER.encode() not in f.read_bytes(), f"marker written to {f.name}"


def _verify(checkout: Path, *args: str) -> list[str]:
    return [str(checkout / _ES_REL / "verify.py"), *args]


def _render(checkout: Path, mode: str, out: Path, *args: str) -> list[str]:
    return [str(checkout / _ES_REL / "render_v2.py"), "--mode", mode, "--out-dir", str(out),
            "--maeda-scripts", str(checkout / "stub"), *args]


# ------------------------------------------------------- development modes


@pytest.mark.parametrize("sandbox", DETECTORS)
def test_verify_public_only_passes_without_touching_sealed(tmp_path, checkout, sandbox):
    res, log = _run(tmp_path, checkout, _verify(checkout, "--public-only"), sandbox=sandbox)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "PASS (public part only)" in res.stdout and '"slot_plan_sha256": null' in res.stdout
    assert log == ""
    _assert_no_leak(res)


@pytest.mark.parametrize("sandbox", DETECTORS)
def test_verify_public_only_failure_and_exception_paths(tmp_path, checkout, sandbox):
    bad = tmp_path / "rows.csv"
    bad.write_text("date,region,product,channel,revenue,units,rep_id\n", encoding="utf-8")
    fail, log = _run(tmp_path, checkout,
                     _verify(checkout, "--public-only", "--data-path", str(bad)), sandbox=sandbox)
    assert fail.returncode == 1 and "FAIL" in fail.stderr and log == ""
    _assert_no_leak(fail)
    crash, log = _run(tmp_path, checkout,
                      _verify(checkout, "--public-only", "--data-path", str(tmp_path / "absent.csv")), sandbox=sandbox)
    assert crash.returncode != 0 and "Traceback" in crash.stderr and log == ""
    _assert_no_leak(crash)


@pytest.mark.parametrize("sandbox", DETECTORS)
@pytest.mark.parametrize("mode,events", [("baseline", 0), ("v1-only", 12), ("public", None)])
def test_render_development_modes_never_touch_sealed(tmp_path, checkout, mode, events, sandbox):
    out = tmp_path / "out"
    res, log = _run(tmp_path, checkout, _render(checkout, mode, out), sandbox=sandbox)
    assert res.returncode == 0, res.stderr[-2000:]
    assert log == ""
    if events is not None:
        assert f'"events_rendered": {events}' in res.stdout
    _assert_no_leak(res, out)


# ----------------------------------------------- refusals (no access either)


@pytest.mark.parametrize("flag", ["--freeze", "--write-receipt", "--write-digests", "--write-manifest"])
def test_verify_public_only_refuses_formal_options(tmp_path, checkout, flag):
    res, log = _run(tmp_path, checkout, _verify(checkout, "--public-only", flag))
    assert res.returncode == 2 and "cannot be combined" in res.stderr and log == ""
    _assert_no_leak(res)


def test_verify_requires_an_explicit_scope(tmp_path, checkout):
    for args in ([], ["--freeze"], ["--write-receipt"], ["--public-only", "--sealed"]):
        res, log = _run(tmp_path, checkout, _verify(checkout, *args))
        assert res.returncode == 2 and log == "", args
        _assert_no_leak(res)


def _sealed_spellings(tmp_path: Path, checkout: Path) -> dict[str, Path]:
    link = tmp_path / "innocent"
    link.symlink_to(checkout / "eval" / "sealed", target_is_directory=True)
    chain = tmp_path / "chain"
    chain.symlink_to("innocent")
    return {
        "direct": checkout / "eval" / "sealed" / "rows.csv",
        "relative": Path("eval/sealed/rows.csv"),
        "case": checkout / "EVAL" / "Sealed" / "rows.csv",
        "dotdot": Path(f"{checkout}/eval/sealed/../sealed/rows.csv"),
        "symlink": link / "rows.csv",
        "symlink-chain": chain / "rows.csv",
    }


@pytest.mark.parametrize("option", ["--data-path", "--baseline-path"])
def test_verify_public_only_refuses_paths_into_sealed(tmp_path, checkout, option):
    for name, path in _sealed_spellings(tmp_path, checkout).items():
        res, log = _run(tmp_path, checkout, _verify(checkout, "--public-only", option, str(path)))
        assert res.returncode != 0 and "SealedPathError" in res.stderr and log == "", name
        _assert_no_leak(res)


def test_render_development_modes_refuse_paths_into_sealed(tmp_path, checkout):
    for name, path in _sealed_spellings(tmp_path, checkout).items():
        for argv in (_render(checkout, "baseline", path),
                     _render(checkout, "public", tmp_path / "o", "--maeda-scripts", str(path))):
            res, log = _run(tmp_path, checkout, argv)
            assert res.returncode != 0 and "SealedPathError" in res.stderr and log == "", name
            _assert_no_leak(res)


# ---------------------------------------------- positive controls: it trips


@pytest.mark.parametrize("probe", ["os.path.exists(p)", "Path(p).is_file()", "Path(p).resolve()",
                                   "os.stat(p)", "os.listdir(os.path.dirname(p))", "open(p).read()"])
def test_tripwire_catches_each_kind_of_access(tmp_path, checkout, probe):
    script = tmp_path / "probe.py"
    target = checkout / "eval" / "sealed" / "slot_plan.yaml"
    script.write_text(
        f"import os\nfrom pathlib import Path\np = {str(target)!r}\n"
        f"try:\n    {probe}\nexcept BaseException:\n    pass\n", encoding="utf-8")
    _, log = _run(tmp_path, checkout, [str(script)])
    assert log != "", "a swallowed access must still be recorded"


@pytest.mark.parametrize("sandbox", DETECTORS)
def test_formal_modes_do_trip_the_detectors(tmp_path, checkout, sandbox):
    for argv in (_verify(checkout, "--sealed"), _render(checkout, "v2", tmp_path / "out")):
        res, log = _run(tmp_path, checkout, argv, sandbox=sandbox)
        assert res.returncode != 0
        assert ("Operation not permitted" in res.stderr) if sandbox else log != ""


# ------------------------------------------------------------- redaction


def test_redact_ids_withholds_messages_naming_sealed_events():
    import importlib.util

    spec = importlib.util.spec_from_file_location("verify_redact", _ROOT / _ES_REL / "verify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    msgs = [f"EVT-V2-002: segment {MARKER}", "EVT-V2-0021: other id", "public rule",
            f"slot (EVT-V2-002) {MARKER}"]
    out = mod._redact_ids(msgs, {"EVT-V2-002"})
    assert out == ["EVT-V2-0021: other id", "public rule", "2 issue(s) on sealed events (details withheld)"]
    assert mod._redact_ids(msgs, set()) == msgs
