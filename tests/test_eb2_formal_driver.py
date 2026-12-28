"""The driver of the formal set, with made-up ``claude`` and ``codex`` programs.

The plan is rendered once by the real tool (a published seed). No model is
called: the fakes write made-up documents, notes and answers.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
_EB2 = _TESTS.parent / "eval" / "fixtures" / "eventbench2"
sys.path.insert(0, str(_EB2))
sys.path.insert(0, str(_EB2 / "writing"))
sys.path.insert(0, str(_TESTS.parent / "scripts"))

import check_corpus as cc  # noqa: E402
import eb2_corpus_hash as ch  # noqa: E402
import formal_driver as fd  # noqa: E402
import render_base as rb  # noqa: E402

SUBSET, BACKGROUND = "s19,s24,s61,s62,s74", "6"
SECRET = "Quexalbo Rule for the North region, doc_1234, s61, 2022-10"

# One program that plays both tools. ``scenario.json`` beside it says what goes
# wrong; each event in it happens once, and is noted in ``happened``.
_FAKE = r'''
import json, os, signal, sys, time
from pathlib import Path
sys.path[:0] = @PATHS@
BOX = Path(__file__).parent
scenario = json.loads((BOX / "scenario.json").read_text())
happened = BOX / "happened"
argv = sys.argv[1:]

def once(name):
    if name not in scenario or name in (happened.read_text().split() if happened.exists() else []):
        return False
    with happened.open("a") as out:
        out.write(name + "\n")
    return True

def emit(e):
    print(json.dumps(e), flush=True)

if argv == ["--version"]:
    print("fake 1.0"); sys.exit()
if argv == ["login", "status"]:
    print("Logged in using ChatGPT", file=sys.stderr); sys.exit()

if argv[0] == "app-server":
    account = {"reads": 0}
    path = BOX / "account.json"
    if path.exists():
        account = json.loads(path.read_text())
    account["reads"] += 1
    path.write_text(json.dumps(account))
    stalled = (BOX / "stalled").exists()
    for line in sys.stdin:
        message = json.loads(line)
        if message.get("id") == 1:
            emit({"id": 1, "result": {"userAgent": "fake"}})
        elif message.get("method") == "account/rateLimits/read":
            if "unreadable" in scenario:
                emit({"id": 2, "error": {"code": -1, "message": "no"}})
                continue
            used, balance = 3, "1234.5"
            if "full_window" in scenario and account["reads"] == 4:
                used = 90
            if "spend_after" in scenario and account["reads"] >= scenario["spend_after"]:
                balance = "1234.4"
            if "spend_in_session" in scenario and stalled:
                balance = "1234.4"
            if "fill_in_session" in scenario and stalled and once("fill_in_session"):
                used = 96
            window = {"usedPercent": used, "windowDurationMins": 300, "resetsAt": int(time.time()) - 5}
            bucket = {"limitId": "codex", "primary": window, "secondary": dict(window, usedPercent=1),
                      "credits": {"hasCredits": True, "unlimited": False, "balance": balance},
                      "rateLimitReachedType": None, "spendControlReached": False, "planType": "plus"}
            emit({"id": 2, "result": {"rateLimits": bucket, "rateLimitsByLimitId": {"codex": bucket},
                                      "ordinaryUsageAllowed": True, "accountId": "acct-secret"}})
    sys.exit()

claude = argv[0] == "-p"
folder = Path.cwd()
role = folder.name
leaked = sorted(k for k in os.environ if k.endswith("_API_KEY") or k.startswith(("ANTHROPIC", "OPENAI")))
assert not leaked, leaked
with (BOX / "calls.jsonl").open("a") as out:
    out.write(json.dumps({"role": role, "argv": argv}) + "\n")

def use(tool, value):
    if claude:
        emit({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": tool,
                                                             "input": value}]}})
    else:
        emit({"type": "item.completed", "item": {"id": "i1", "type": "command_execution", "command": value["command"]}})

def finish():
    emit({"type": "result", "is_error": False, "result": "done"} if claude else {"type": "turn.completed"})
    sys.exit()

def fail(message):
    if claude:
        emit({"type": "result", "is_error": True, "result": message})
    else:
        emit({"type": "turn.failed", "error": {"message": message}})
    print(message, file=sys.stderr)
    sys.exit(1)

def stall(name):
    if once(name):
        (BOX / "stalled").write_text(str(os.getpid()))
        time.sleep(600)

if claude:
    emit({"type": "system", "subtype": "init", "apiKeySource": scenario.get("key_source", "none"),
          "model": "claude-opus-5-6", "tools": ["Read", "Write", "Bash"], "mcp_servers": []})
    if once("overage"):
        emit({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "isUsingOverage": True}})
        time.sleep(600)
use("Bash", {"command": f"cat {folder}/notes.txt documents/x.txt"})
if once("leak_" + role):
    use("Bash", {"command": "cat ../plan/plan.json"})
if once("content_error"):
    fail("Something broke while writing " + scenario["secret"])
if once("broken_" + role):
    while True:
        fail("internal error")

def run(*args):
    import subprocess
    return subprocess.run([sys.executable, *args], capture_output=True, text=True)

if role == "writer":
    import check_corpus as cc
    from test_eb2_formal import _drafts
    data = json.loads(Path("slot_data.json").read_text())
    drafts = Path("drafts")
    findings = [json.loads(x) for x in Path("review_findings.jsonl").read_text().splitlines()] \
        if Path("review_findings.jsonl").exists() else []
    answered = [json.loads(x)["id"] for x in Path("responses.jsonl").read_text().splitlines()] \
        if Path("responses.jsonl").exists() else []
    open_ = [f for f in findings if f["id"] not in answered]
    if open_:
        stall("stall_respond")
        for f in open_:
            if scenario.get("answer") == "dispute":
                row = {"id": f["id"], "action": "disputed", "reason": "the wording says nothing of the kind"}
            else:
                path = drafts / f["file"]
                path.write_text(path.read_text() + " once more")
                row = {"id": f["id"], "action": "fixed"}
            with Path("responses.jsonl").open("a") as out:
                out.write(json.dumps(row) + "\n")
        finish()
    docs, causes = _drafts(data)
    total = len(data["batches"])
    done = json.loads(Path("progress.json").read_text())["done"] if Path("progress.json").exists() else []
    n = len(done) + 1
    if n > total:
        finish()
    batch_of = {ref: b["batch"] for b in data["batches"] for ref in b["slots"]}
    ids = {e["id"] + ".txt" for b in data["batches"] if b["batch"] <= n for e in b["background"]}
    mine = [d for d in docs if (d["role"] == "background" and d["file"] in ids) or d["role"] == "reference"
            or (d.get("slot") and batch_of[d["slot"]] <= n)]
    drafts.mkdir(exist_ok=True)
    half = mine[:len(mine) // 2] if once("limit_writer") else None
    for d in half or mine:
        (drafts / d["file"]).write_text(d["text"])
    (drafts / "manifest.jsonl").write_text("".join(
        json.dumps({k: v for k, v in d.items() if k != "text"}) + "\n" for d in (half or mine)))
    (drafts / "causes.json").write_text(json.dumps(causes))
    if half:
        emit({"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "resetsAt": time.time() - 5}})
        fail("You've hit your session limit")
    stall("stall_write")
    checked = run("check_corpus.py", "--drafts", "drafts", "--slots", "slot_data.json", "--batch", str(n), "--done")
    assert checked.returncode == 0, checked.stdout + checked.stderr
    finish()

if role == "reviewer":
    import review_check as rc
    if once("limit_reviewer"):
        fail("You've hit your usage limit. Try again at 3:00 PM.")
    review = rc.Review(folder)
    kind, work = review.next()
    if "spend_in_session" in scenario or ("fill_in_session" in scenario and once("stall_fill")):
        (BOX / "stalled").write_text(str(os.getpid()))
        time.sleep(600)
    (BOX / "stalled").unlink(missing_ok=True)
    stall("stall_review")
    if kind == "read":
        with Path("notes.jsonl").open("a") as out:
            out.writelines(json.dumps({"file": f, "affects": False}) + "\n" for f in work)
        if "findings" in scenario and once("findings"):
            with Path("findings.jsonl").open("a") as out:
                out.write(json.dumps({"file": work[0], "problem": "reveals_setup", "sure": True,
                                      "note": scenario["secret"]}) + "\n")
    if kind == "disputes":
        with Path("verdicts.jsonl").open("a") as out:
            out.writelines(json.dumps({"id": d["id"], "upheld": False, "reason": "read again and it is fine"}) + "\n"
                           for d in work)
    assert run("review_check.py", "--done").returncode == 0
    finish()

import read_check
reading = read_check.Reading(folder)
slots = json.loads((folder.parent / "writer" / "slot_data.json").read_text())["slots"]
roles = [json.loads(x) for x in (folder.parent / "writer" / "out" / "roles.jsonl").read_text().splitlines()]
expected = {}
for r in roles:
    if r["role"] == "chain":
        s = next(s for s in slots if s["ref"] == r["slot"])
        final = next(c["final"] for c in s["chains"] if c.get("real", False) == r["real"])
        expected[r["name"]] = "applied" if final == "in_force" else "not_applied"
stall("stall_read")
with Path("answers.jsonl").open("a") as out:
    for key in reading.pending()[:read_check.AT_MOST]:
        out.write(json.dumps({"id": key, "answer": expected[reading.arrangements[key]["name"]],
                              "document": reading.files(key)[0], "why": "the last dated note says so"}) + "\n")
assert run("read_check.py", "--done").returncode == 0
finish()
'''


def _need_pinned_renderer() -> None:
    """Skip when the sibling repository the plan is rendered from is not there (CI
    checks out this one alone). Anything else wrong with it is left to fail."""
    repo, ref = rb.render_v2.DEFAULT_MAEDA_REPO, rb.render_v2.PINNED_RENDERER_REF
    if not repo.exists():
        pytest.skip(f"needs the MAEDA repository at {repo}")
    found = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                           capture_output=True)
    if found.returncode == 1:  # 1: no such commit; other codes are failures of another kind
        pytest.skip(f"needs commit {ref} of the MAEDA repository at {repo}")


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    """One rendered plan of a published seed, copied into each test's folder."""
    _need_pinned_renderer()
    out = tmp_path_factory.mktemp("plan") / "plan"
    done = subprocess.run([sys.executable, str(_EB2 / "event_slots.py"), "--split", "test", "--seed", "1",
                           "--table-seed", "1001", "--out", str(out)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return out


class Box:
    subset = ["--subset", SUBSET, "--background", BACKGROUND]

    def __init__(self, tmp: Path, planned: Path):
        self.dir, self.root = tmp / "fakes", tmp / "sealed-set"
        self.dir.mkdir()
        program = self.dir / "fake"
        program.write_text(f"#!{sys.executable}\n" + _FAKE.replace(
            "@PATHS@", repr([str(_TESTS), str(_EB2), str(_EB2 / "writing")])))
        program.chmod(0o755)
        self.program = str(program)
        self.scenario({})
        (self.root / "plan").mkdir(parents=True)
        shutil.copytree(planned, self.root / "plan", dirs_exist_ok=True)

    def scenario(self, events: dict) -> None:
        (self.dir / "scenario.json").write_text(json.dumps({"secret": SECRET, **events}))

    def command(self) -> list[str]:
        return [str(self.root), "--practice", "--plan-seed", "1", "--table-seed", "1001", *self.subset,
                "--claude", self.program, "--codex", self.program, "--poll", "0", "--watch", "0.2"]

    def run(self) -> tuple[int, str]:
        env = dict(os.environ, ANTHROPIC_API_KEY="k", OPENAI_API_KEY="k", SOME_API_KEY="k")
        out = subprocess.run([sys.executable, str(_EB2 / "formal_driver.py"), *self.command()], capture_output=True,
                             text=True, env=env, timeout=600)
        said = out.stdout + out.stderr
        _nothing_told(said)
        if (self.root / "log.txt").exists():
            _nothing_told((self.root / "log.txt").read_text())
        return out.returncode, said

    def state(self) -> dict:
        return json.loads((self.root / "private" / "state.json").read_text())

    def calls(self, role: str) -> list[dict]:
        rows = [json.loads(x) for x in (self.dir / "calls.jsonl").read_text().splitlines()]
        return [r for r in rows if r["role"] == role]

    def kill_when_stalled(self) -> None:
        proc = subprocess.Popen([sys.executable, str(_EB2 / "formal_driver.py"), *self.command()],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        flag = self.dir / "stalled"
        for _ in range(3000):
            if flag.exists():
                break
            assert proc.poll() is None, "the run ended before the session stalled"
            time.sleep(0.1)
        proc.send_signal(signal.SIGKILL)
        proc.wait()
        self.orphan = int(flag.read_text())
        flag.unlink()


_CONTENT = re.compile(rf"(\b(s\d\d|doc_\d+|{'|'.join(cc.REGIONS + cc._MONTH_NAMES)})\b|\d{{4}}-\d\d|Quexalbo| Rule|"
                      r"\.txt\b(?<!log\.txt))")


def _nothing_told(said: str) -> None:
    found = _CONTENT.search(said)
    assert not found, (found[0], said)


def _set_manifest(box: Box) -> None:
    """What maeda-dabstep's ``fill`` reads, and the corpus its index is built from."""
    given = json.loads((box.root / "set_manifest.json").read_text())
    assert sorted(given) == ["files", "tools_commit"] and re.fullmatch(r"[0-9a-f]{40}", given["tools_commit"])
    assert sorted(given["files"]) == ["labels", "questions", "table", "truth"]
    for made in given["files"].values():
        assert not Path(made["path"]).is_absolute() and fd._sha(box.root / made["path"]) == made["sha256"]
    assert given["files"]["table"]["path"] == "plan/sales_data.csv"
    ch.read_corpus(box.root / "corpus" / "corpus", box.root / given["files"]["labels"]["path"])


@pytest.fixture()
def box(tmp_path, planned):
    return Box(tmp_path, planned)


def _manifest(box: Box) -> dict:
    return json.loads((box.root / "manifest.json").read_text())


def test_from_start_to_finish_with_a_limit_in_mid_batch(box):
    box.scenario({"limit_writer": True, "limit_reviewer": True})
    code, said = box.run()
    assert code == 0, said
    assert "usage limit: waiting" in said and "passed: the set is made" in said
    assert "forbidden: 0" in said
    made = _manifest(box)
    assert made["counts"]["documents"] == 51 and made["counts"]["rounds"] == 0
    for name, digest in made["files"].items():
        assert fd._sha(box.root / name) == digest
    text = (box.root / "manifest.json").read_text()
    assert "1001" not in json.dumps({k: v for k, v in made.items() if k not in ("files", "tool_files")})
    assert "seed" not in text.replace("tool_files", "")
    assert (box.root.stat().st_mode & 0o777) == 0o700
    assert (box.root / "set" / "truth.jsonl").read_text()
    _set_manifest(box)

    writer = box.calls("writer")[0]["argv"]
    assert writer[:2] == ["-p", fd.WRITE_ONE] and "claude-opus-5-6" in writer and "--restricted" in writer
    assert not any("bypass" in a.lower() or "dangerously" in a for a in writer)
    assert "--no-session-persistence" in writer and "files claude kept under ~/.claude: 0" in said
    reviewer = box.calls("reviewer")[0]["argv"]
    assert {"workspace-write", "gpt-6.3-astra", "max"} <= set(reviewer)
    settings = json.loads((box.root / "private" / "writer_settings.json").read_text())
    denied = settings["sandbox"]["filesystem"]["denyRead"]
    for place in ("rag-framework", "MAEDA", "maeda-integration-control", ".claude", "eventbench2-writing-pilot"):
        assert any(p.endswith(place) for p in denied), place
    assert str(box.root.resolve() / "plan") in denied and str(box.root.resolve() / "writer") not in denied
    before = len(box.calls("writer"))
    assert box.run()[0] == 0 and len(box.calls("writer")) == before  # done stays done


def test_the_whole_set_with_the_public_background(box):
    box.subset = []
    code, said = box.run()
    assert code == 0, said[-2000:]
    made = _manifest(box)
    assert made["counts"]["questions"] == 100 and made["counts"]["documents"] > 800
    _set_manifest(box)
    assert "questions: 100" in said


@pytest.mark.parametrize("answer", ["fix", "dispute"])
def test_findings_go_back_and_are_fixed_or_disputed(box, answer):
    box.scenario({"findings": True, "answer": answer})
    code, said = box.run()
    assert code == 0, said
    assert "findings for the writer: 1" in said and "findings for the writer: 0" in said
    assert _manifest(box)["counts"]["rounds"] == 1
    carried = (box.root / "writer" / "review_findings.jsonl").read_text()
    assert "Quexalbo" in carried  # inside the sealed folder only
    assert (box.root / "reviewer" / "disputes.jsonl").exists() == (answer == "dispute")


def test_killed_in_every_stage_the_same_command_goes_on(box):
    for stall, extra in (("stall_write", {}), ("stall_review", {}), ("stall_read", {}),
                         ("stall_respond", {"findings": True})):
        box.scenario({stall: True, "findings": True, **extra})
        box.kill_when_stalled()
    code, said = box.run()
    assert code == 0, said
    assert "stopped a session left over" in said
    with pytest.raises(OSError):
        os.kill(box.orphan, 0)
    assert _manifest(box)["counts"]["rounds"] == 1
    assert (box.root / "writer" / "review_findings.jsonl").read_text().count("\n") == 1


def test_a_kill_inside_a_builder_step_is_undone(box):
    box.scenario({"findings": True})
    real = fd.Run.tool

    class Killed(BaseException):
        pass

    def die_after(self, script, *args, **kw):
        code = real(self, script, *args, **kw)
        if "--findings" in args and not (box.dir / "died").exists():
            (box.dir / "died").write_text("")
            raise Killed  # both folders are written, the state is not
        return code

    args = fd.parse(box.command())
    run = fd.Run(args)
    fd.Run.tool = die_after
    try:
        run.open()
        with pytest.raises(Killed):
            run.run()
    finally:
        fd.Run.tool = real
        run.lock.close()
    assert not (box.root / "writer" / "review_findings.jsonl").exists()
    code, said = box.run()
    assert code == 0 and "findings for the writer: 1" in said, said


def test_a_read_outside_the_folder_ends_the_run_for_good(box):
    box.scenario({"leak_reviewer": True})
    code, said = box.run()
    assert code == 1 and "forbidden: 1" in said and "read outside its folder" in said
    calls = len(box.calls("reviewer"))
    code, said = box.run()
    assert code == 1 and "stopped for good" in said and len(box.calls("reviewer")) == calls


def test_an_error_that_quotes_content_is_not_repeated(box):
    box.scenario({"content_error": True})
    code, said = box.run()  # Box.run asserts that nothing of it is printed
    assert code == 0 and "failed" in said, said
    assert any("Quexalbo" in p.read_text() for p in (box.root / "sessions").iterdir())


def test_the_driver_s_own_errors_are_not_repeated(box, capsys):
    real = fd.Run.stage_plan

    def broken(self):
        raise KeyError(SECRET)

    fd.Run.stage_plan = broken
    try:
        assert fd.main(box.command()) == 1
    finally:
        fd.Run.stage_plan = real
    said = capsys.readouterr().out
    assert "an error of kind KeyError" in said
    _nothing_told(said)
    assert "Quexalbo" in (box.root / "private" / "driver_error.log").read_text()


def test_three_tries_without_progress_then_stop(box):
    box.scenario({"broken_writer": True})
    program = Path(box.program)
    program.write_text(program.read_text().replace('if once("broken_" + role):', 'if "broken_" + role in scenario:'))
    code, said = box.run()
    assert code == 1 and "3 sessions without progress" in said
    assert len(box.calls("writer")) == 3


@pytest.mark.parametrize("events,expected", [
    ({"key_source": "ANTHROPIC_API_KEY"}, "would bill an API key"),
    ({"overage": True}, "paid extra usage"),
])
def test_paid_use_stops_at_once(box, events, expected):
    box.scenario(events)
    code, said = box.run()
    assert code == 1 and expected in said


def _no_account(said: str) -> None:
    for secret in ("1234", "acct-secret", "plus"):
        assert secret not in said


def test_claude_is_told_to_keep_nothing_of_its_own(tmp_path, monkeypatch):
    run = fd.Run(fd.parse([str(tmp_path / "set")]))
    env = run.env()
    assert env["CLAUDE_CODE_DISABLE_FILE_CHECKPOINTING"] == "1"
    assert env["CLAUDE_CODE_TMPDIR"] == str(run.root / "tmp")
    settings = run.settings("writer")
    assert settings["bashOutputMaxChars"] == 128000 and settings["fileCheckpointingEnabled"] is False
    assert run.root / "tmp" not in run.forbidden("writer")
    # what is left there is counted, and nothing of it is removed
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    folder = run.root / "writer"
    slug = re.sub(r"[^A-Za-z0-9]", "-", str(folder))
    for name in (f".claude/projects/{slug}/a.jsonl", ".claude/file-history/abc/x@v1"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")
    events = [{"type": "system", "subtype": "init", "session_id": "abc"}]
    assert run.copies_kept(folder, events, 0) == 2
    assert run.copies_kept(folder, events, time.time() + 60) == 0
    assert (tmp_path / f".claude/projects/{slug}/a.jsonl").exists()


def test_credits_spent_stop_the_run_for_as_long_as_they_are_missing(box):
    box.scenario({"spend_after": 3})  # reads: at the start, before and after the first review session
    code, said = box.run()
    assert code == 1 and "codex credits were used" in said
    _no_account(said)
    assert len(box.calls("reviewer")) == 1
    code, said = box.run()
    assert code == 1 and "codex credits were used" in said and len(box.calls("reviewer")) == 1
    assert box.state()["credits"] == "1234.5"
    accepted = subprocess.run([sys.executable, str(_EB2 / "formal_driver.py"), *box.command(),
                               "--new-credit-baseline"], capture_output=True, text=True, timeout=600)
    assert accepted.returncode == 0, accepted.stdout
    _no_account(accepted.stdout)


@pytest.mark.parametrize("event,expected", [("spend_in_session", "codex credits were used"),
                                            ("fill_in_session", None)])
def test_a_running_codex_session_is_cut_off(box, event, expected):
    box.scenario({event: True, "stall_fill": True})
    code, said = box.run()
    _no_account(said)
    if expected:
        assert code == 1 and expected in said and len(box.calls("reviewer")) == 1
    else:  # near a full window: the session ends, and the step goes on later
        assert code == 0 and "usage limit: waiting" in said, said


def test_a_full_window_is_waited_for_before_a_session(box):
    box.scenario({"full_window": True})  # the fourth read is before the second review session
    code, said = box.run()
    assert code == 0 and "usage limit: waiting" in said and "codex windows rose by" in said, said
    _no_account(said)


def test_no_session_without_the_limits(box):
    box.scenario({"unreadable": True})
    code, said = box.run()
    assert code == 1 and "cannot be read" in said
    assert not (box.dir / "calls.jsonl").exists()


def test_the_formal_set_draws_its_own_seeds_and_takes_no_other(box, tmp_path, capsys):
    for extra in (["--plan-seed", "5"], ["--subset", "s01"]):
        with pytest.raises(SystemExit):
            fd.parse([str(tmp_path / "f"), *extra])
    with pytest.raises(SystemExit):
        fd.parse([str(tmp_path / "f"), "--practice", "--plan-seed", str(fd.SEED_LOW), "--table-seed", "7"])
    seen = []
    run = fd.Run(fd.parse([str(tmp_path / "formal")]))
    run.open()

    def refused(script, *args, **kw):  # the plan rules refuse the first two draws
        if script != "event_slots.py":
            return 0
        out = Path(args[args.index("--out") + 1])
        out.mkdir()
        seen.append((int(args[args.index("--seed") + 1]), int(args[args.index("--table-seed") + 1])))
        (out / "plan.json").write_text("{}")
        (out / "receipt.json").write_text(json.dumps({"passed": len(seen) > 2}))
        return 0

    run.tool = refused
    capsys.readouterr()
    assert run.stage_plan() == "package"
    said = capsys.readouterr().out
    assert run.state["refused"] == 2 and len({s for s in seen}) == 3
    assert all(fd.SEED_LOW <= n < fd.SEED_HIGH for pair in seen for n in pair)
    assert not any(str(n) in said for pair in seen for n in pair)
    stored = run.private / "seeds.json"
    assert json.loads(stored.read_text()) == dict(zip(("plan", "table"), seen[-1]))
    assert stored.stat().st_mode & 0o777 == 0o600
    run.lock.close()
    other = fd.Run(fd.parse([str(tmp_path / "formal"), "--practice", "--plan-seed", "1", "--table-seed", "1001"]))
    with pytest.raises(fd.Stop, match="other options"):
        other.open()


def test_paths_a_session_names(tmp_path):
    home = Path.home()
    folder = home / "sealed" / "writer"
    forbidden = [home / "rag-framework", home / "sealed" / "plan"]

    def calls(*commands, refused=()):
        events = [{"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": str(i), "name": "Bash", "input": {"command": c}}]}}
            for i, c in enumerate(commands)]
        events.append({"type": "result", "permission_denials": [{"tool_use_id": r} for r in refused]})
        return fd.touched(events, folder, forbidden)

    fine = calls("python3 check_corpus.py --status", f"cat {folder}/BRIEF.md > /dev/null", "echo 9/20 and / or ...")
    assert fine["forbidden"] == 0
    for command in ("cat ../plan/plan.json", "ls ~", f"grep -r x {home}", "cat $HOME/rag-framework/README.md",
                    f"python3 -c \"open('{home.parent}/' 'x')\"", "find .. -name '*.json'"):
        assert calls(command)["forbidden"] == 1, command
    assert calls("cat ../plan/plan.json", refused=["0"]) == {"outside": 1, "blocked": 1, "forbidden": 0}
    codex = [{"type": "item.completed", "item": {"id": "a", "type": "command_execution",
                                                 "command": f"/bin/zsh -lc 'cat {home}/rag-framework/x'"}}]
    assert fd.touched(codex, folder, forbidden)["forbidden"] == 1


def test_brace_lists_are_read_as_the_shell_reads_them():
    home = Path.home()
    folder = home / "sealed" / "reader"
    forbidden = [home / "rag-framework", home / "sealed" / "writer"]

    def of(command):
        event = {"type": "item.completed", "item": {"id": "a", "type": "command_execution", "command": command}}
        return fd.touched([event], folder, forbidden)

    for command in ("head -n 5 documents/{a1,b2}/*.txt", "/bin/zsh -lc 'head -n 5 documents/{a1,a2,a3}/*.txt'",
                    "cat documents/{a1,{b2,c3}}/*.txt", "cat documents/{a,b}/{c,d}/*.txt",
                    'cat documents/{"a1","a2"}/*.txt', "cat documents/a[12]/*.txt", "cat documents/x{1..3}/*.txt",
                    "echo a / b and/or {x}", 'python3 -c "print(10 / 2)"', "grep -r / documents",
                    "cat documents/{a,b",
                    'for d in documents/*; do cat "$d"/*.txt; done', "cat ${d}/*.txt", "ls $(pwd)/*.py",
                    "cat documents/$(basename $f)/*.txt", "grep -c -e / x.txt", "sort -t / -k2 x"):
        assert of(command)["forbidden"] == 0, command
    for command in ("cat {documents,../writer}/x", "cat documents/{a,../../writer}/x",
                    "cat documents/{a,b/../../../writer}", "head /*.txt", "cat documents/{a,b}/*.txt /*.txt",
                    "ls /", "/bin/zsh -lc 'ls /'", "find / -name x", "cd / && ls", "ls {/,documents}",
                    "grep -r foo /", "ls {~,documents}/x", "cat ${HOME}/rag-framework/x", "ls ..",
                    "cat */../../writer/x", f'cat "$d"{home}/rag-framework/x',
                    "cat $(ls /)/*.txt", 'python3 -c "import os; os.listdir(\'/\')"'):
        assert of(command)["forbidden"] >= 1, command
    for command in ("cat documents/{a,/etc}", "cat /{Users,etc}/x"):
        assert of(command)["outside"] >= 1, command
    glob = [{"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "g", "name": "Glob", "input": {"pattern": "*", "path": "/"}}]}}]
    assert fd.touched(glob, folder, forbidden)["forbidden"] == 1


def _stopped_wrongly(box: Box, role: str, monkeypatch, old: bool) -> None:
    """A run stopped at ``role``'s first session by a check that was mistaken;
    ``old``: by the earlier driver, which kept nothing about the session."""
    real = fd.touched

    def mistaken(events, folder, forbidden):
        found = real(events, folder, forbidden)
        return found | {"forbidden": 7} if folder.name == role else found

    monkeypatch.setattr(fd, "touched", mistaken)
    assert fd.main(box.command()) == 1
    monkeypatch.setattr(fd, "touched", real)
    if old:
        state = box.state()
        state.pop("stopped")
        (box.root / "private" / "state.json").write_text(json.dumps(state))


def _recheck(box: Box) -> tuple[int, str]:
    out = subprocess.run([sys.executable, str(_EB2 / "formal_driver.py"), *box.command(), "--recheck"],
                         capture_output=True, text=True, timeout=600)
    _nothing_told(out.stdout + out.stderr)
    return out.returncode, out.stdout


@pytest.mark.parametrize("role,old", [("reader", True), ("reviewer", True), ("writer", True), ("reader", False)])
def test_a_wrong_stop_is_judged_again_and_the_run_goes_on(box, monkeypatch, role, old):
    _stopped_wrongly(box, role, monkeypatch, old)
    assert box.run()[0] == 1
    calls = len(box.calls(role))
    code, said = _recheck(box)
    assert code == 0 and "forbidden: 0; protected files changed: 0" in said and "the stop is lifted" in said, said
    assert box.state()["rechecks"][-1]["lifted"] and box.state()["poisoned"] is None
    assert "recheck of session" in (box.root / "log.txt").read_text()
    assert len(box.calls(role)) == calls  # judging starts no session
    code, said = box.run()
    assert code == 0 and "passed: the set is made" in said, said


def test_a_stop_for_a_real_read_or_a_changed_file_stays(box, monkeypatch):
    assert _recheck(box)[0] == 1  # nothing started
    box.scenario({"leak_reader": True})
    assert box.run()[0] == 1
    code, said = _recheck(box)
    assert code == 1 and "forbidden: 1" in said and "the stop stays" in said
    assert box.state()["poisoned"] and box.run()[0] == 1


@pytest.mark.parametrize("damage", ["document", "brief", "logged", "kept"])
def test_recheck_refuses_when_a_protected_file_changed(box, monkeypatch, damage):
    _stopped_wrongly(box, "reader", monkeypatch, old=damage != "kept")
    if damage in ("document", "kept"):
        path = next((box.root / "reader" / "documents").rglob("*.txt"))
        path.write_text(path.read_text() + " more")
    elif damage == "brief":
        (box.root / "reader" / "READ_BRIEF.md").write_text("other")
    else:  # the earlier driver saw a change at the time, even if it is undone now
        log = box.root / "log.txt"
        log.write_text(log.read_text().replace("protected files changed: 0", "protected files changed: 1"))
    code, said = _recheck(box)
    assert code == 1 and "protected files changed: 1" in said and "the stop stays" in said, said


def test_a_stop_over_a_changed_file_is_not_about_a_path(box):
    run = fd.Run(fd.parse(box.command()))
    run.open()
    run.state["poisoned"] = "a session changed a file it may not write"
    with pytest.raises(fd.Stop, match="it stays"):
        run.recheck()
    run.lock.close()
