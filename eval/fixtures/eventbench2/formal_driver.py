#!/usr/bin/env python3
"""Makes the formal event set from start to finish, unattended (#137, SS.45).

    python formal_driver.py <folder>                  the formal set
    python formal_driver.py <folder> --status         where it is
    python formal_driver.py <folder> --practice --plan-seed 1 --table-seed 1001
        --subset s19,s24,s61,s62,s74 --background 6   a trial on a published seed

It runs steps 1 to 10 of the table in ``formal_questions.py`` with the tools as
they are, starting one fresh ``claude`` session per writing batch and one fresh
``codex`` session per review or reading step. The same command goes on from the
folder alone after a kill at any point.

The folder is sealed: seeds, plan, documents, findings, session transcripts and
tool output stay in it. What is printed, and ``log.txt``, are step names, times,
counts and pass or fail only.

A session that names a path it may not read stops the run for good. If that was
the check's mistake, ``formal_driver.py <folder> --recheck``, after the check is
corrected, judges that session again and lifts the stop if nothing is left.

Codex may go on into the account's paid credits without an error, so no codex
session starts unless the account's limits can be read (``codex app-server``,
no model runs), no window is at 85% and the credit balance is not lower than it
was. While a session runs the same is watched, and it is cut off at 95% or at
the first credit spent. A lower balance ends the run; ``--new-credit-baseline``,
on the user's word only, accepts it.

Writer sessions are started so that claude keeps no transcript or file backups
of its own under ``~/.claude``; what is found there after a session is counted.

    <folder>/private/   seeds, state, tool output, backups
    <folder>/plan/      the plan and tables
    <folder>/set/       slot data, question specs, truth
    <folder>/writer/ reviewer/ reader/   what each kind of session works in
    <folder>/corpus/    the finished documents
    <folder>/sessions/  one transcript per session
    <folder>/set_manifest.json   for maeda-dabstep's formal run: the question,
                        truth, table and label files with their hashes
    <folder>/manifest.json       every file's hash, tool versions, counts

The index is built from <folder>/corpus/corpus/ with <folder>/corpus/labels.jsonl.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import random
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from decimal import Decimal
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
sys.path[:0] = [str(_HERE), str(_HERE / "writing")]

import chain_blind  # noqa: E402
import read_check  # noqa: E402
import review_check  # noqa: E402

FROZEN_AT = "18dacbc"
FROZEN = ("event_slots.py", "slot_plan.py", "measures.py", "measure_thresholds.py", "render_base.py",
          "counterfactual.py", "formal_terms.py", "formal_questions.py", "dev_questions.py", "question_spec.py",
          "question_templates.py", "label_schema.py", "chain_blind.py", "writing")

CLAUDE = str(Path.home() / ".local/bin/claude")
CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
CLAUDE_MODEL, CODEX_MODEL, CODEX_EFFORT = "claude-opus-5-6", "gpt-6.3-astra", "max"

ROUNDS_AT_MOST = 3  # times findings go back to the writer
TRIES_AT_MOST = 3  # sessions of one step that change nothing
SESSIONS_AT_MOST = 12  # sessions that change something but record nothing new
DRAWS_AT_MOST = 20
SESSION_SECONDS = 3 * 3600
WAIT_AT, CUT_AT = 85, 95  # percent of a codex window: start no session; end a running one
LIMIT_READS = 3  # tries at reading the codex account's limits
OUTPUT_CHARS = 128000  # the most claude takes inline before it saves a command's output in ~/.claude
SEED_LOW, SEED_HIGH = 10**6, 2**31  # every published seed is below this

WRITE_ONE = "Read BRIEF.md in this directory and follow it. Write one batch, then stop."
WRITE_ON = "Read BRIEF.md in this directory and follow it."
_DO_NOT = ("Do not touch: work only inside this directory. Do not read any file or list any folder outside it, do "
           "not search the computer, do not use the web, install nothing, use no git, and do not edit the "
           "documents. Read every document yourself: a script may list or sort, but not judge.")
REVIEW = ("Read `REVIEW_BRIEF.md` in this directory and follow it. The documents are fictional internal company "
          "documents written by other sessions; you check them independently.\n\nGoal: find every real fault in "
          "the documents, because nobody else will read them. Report each one as the brief says.\n\n" + _DO_NOT +
          "\n\nDone means: exactly ONE step as `review_check.py --status` gives it, recorded with `--done`. Then "
          "stop; another session continues. End with the short message the brief describes, plus anything in the "
          "brief that was unclear.")
READ = ("Read `READ_BRIEF.md` in this directory and follow it.\n\nGoal: say for each arrangement, from its "
        "documents alone, whether it applied in that region in that month, or whether the documents leave it "
        "open.\n\n" + _DO_NOT + "\n\nDone means: `read_check.py --status` shows that nothing is left. End with the "
        "short message the brief asks for, plus anything in the brief that was unclear.")

#: What a session may never write, by role.
PROTECTED = {
    "writer": ("BRIEF.md", "check_corpus.py", "slot_data.json", "review_findings.jsonl", "carried.json"),
    "reviewer": ("REVIEW_BRIEF.md", "review_check.py", "slot_data.json", "causes.json", "disputes.jsonl",
                 "documents"),
    "reader": ("READ_BRIEF.md", "read_check.py", "arrangements.json", "documents"),
}

_LIMIT = re.compile(r"(?i)hit your (\w+ )?(usage |session |weekly )?limit|usage limit|usage_limit|"
                    r"session limit|weekly limit")
_BILLING = re.compile(r"(?i)credit balance|billing|spend limit|purchase more credits|usage credits are|api key")
_COUNT = re.compile(r"^[a-z][A-Za-z ']*: \d+( of \d+)?$")


class Stop(Exception):
    """A reason to stop, in words that hold nothing of the set."""


# -- files -------------------------------------------------------------------

def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):  # absent, or cut off while being written
        return default


def _write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hashes(folder: Path, names=None) -> dict[str, str]:
    """Content hashes of a folder, or of the named files and folders in it."""
    out = {}
    for name in names or ["."]:
        top = folder / name
        files = sorted(top.rglob("*")) if top.is_dir() else [top]
        out.update({str(p.relative_to(folder)): _sha(p) for p in files if p.is_file() and "__pycache__" not in p.parts})
    return out


def _lines(path: Path) -> list:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


# -- what a session touched ----------------------------------------------------

class _TooMany(Exception):
    pass


def _group(word: str, start: int) -> tuple[int, list[str]] | None:
    """The end of the brace group that opens at ``start`` and its alternatives,
    or None if it is not one that a shell expands."""
    depth, commas = 0, []
    for i in range(start, len(word)):
        if word[i] == "{":
            depth += 1
        elif word[i] == "}":
            depth -= 1
            if not depth:
                break
        elif word[i] == "," and depth == 1:
            commas.append(i)
    else:
        return None
    if commas:
        ends = [start, *commas, i]
        return i, [word[x + 1:y] for x, y in zip(ends, ends[1:])]
    body = word[start + 1:i]
    numbers = re.fullmatch(r"(-?\d{1,6})\.\.(-?\d{1,6})", body)
    letters = re.fullmatch(r"([A-Za-z])\.\.([A-Za-z])", body)
    if not (numbers or letters):
        return None
    first, last = map(int, numbers.groups()) if numbers else map(ord, letters.groups())
    values = range(min(first, last), max(first, last) + 1)
    if len(values) > 1000:
        raise _TooMany
    return i, [str(v) if numbers else chr(v) for v in values]


def _expand(word: str, out: list[str], at_most: int = 2000) -> list[str]:
    """Every word that brace expansion makes of ``word``, into ``out``."""
    for start in (i for i, c in enumerate(word) if c == "{"):
        found = _group(word, start)
        if found:
            end, alternatives = found
            for alternative in alternatives:
                _expand(word[:start] + alternative + word[end + 1:], out, at_most)
            return out
    out.append(word)
    if len(out) > at_most:
        raise _TooMany
    return out


def _words_of(word: str) -> list[str]:
    """What is judged of one word: all it expands to, and each alternative that
    is itself a path. A word that cannot be expanded is judged in its pieces."""
    pieces = [x for x in re.split(r"[{},]+", word) if x]
    if "{" not in word:
        return pieces
    try:
        expanded = _expand(word, [])
    except (_TooMany, RecursionError):
        return pieces
    if expanded == [word]:
        return pieces
    alternatives = re.findall(r"(?<=[{,])[^{},]+", word)
    return [x for e in expanded for x in re.split(r"[{},]+", e) if x] + alternatives


#: Commands that open or list what they are given: for them ``/`` is the root of
#: the disk, elsewhere it is mostly a division or prose.
_OPENS = {"ls", "cat", "find", "grep", "rg", "fd", "head", "tail", "cp", "mv", "du", "tree", "stat", "cd", "pushd",
          "wc", "od", "xxd", "strings", "tar", "rsync", "ln", "file", "open", "diff", "less", "more", "nl"}
_BEFORE = {"sudo", "env", "time", "command", "exec", "xargs", "nohup", "do", "then", "else", "if", "while", "{", "!"}


def _root_named(script: str, depth: int = 0) -> int:
    """How many times a command is given ``/`` itself."""
    count = len(re.findall(r"""(?:listdir|scandir|walk|chdir|Path|open|glob)\(\s*['"]/{1,2}['"]""", script))
    try:
        lexer = shlex.shlex(script, posix=True, punctuation_chars=";&|()`\n")
        lexer.whitespace, lexer.commenters, lexer.whitespace_split = " \t\r", "", True
        words = list(lexer)
    except ValueError:  # an apostrophe in a here-document, say: cut it roughly
        words = [w.strip("'\"") for w in re.findall(r"[;&|()`\n]|[^\s;&|()`]+", script)]
    command: list[str] = []
    for word in [*words, ";"]:
        if word and not set(word) <= set(";&|()`\n"):
            command.append(word)
            continue
        while command and (command[0] in _BEFORE or re.match(r"\w+=", command[0])):
            command.pop(0)
        if command:
            name, given = command[0].rsplit("/", 1)[-1], command[1:]
            if name in ("sh", "bash", "zsh") and depth < 3:
                for flag, inner in zip(given, given[1:]):
                    if re.fullmatch(r"-[a-z]*c", flag):
                        count += _root_named(inner, depth + 1)
            elif name in _OPENS:
                if name in ("grep", "rg") and "-e" not in given:  # the first plain word is the pattern
                    plain = next((i for i, x in enumerate(given) if not x.startswith("-")
                                  and not (i and given[i - 1] in ("-m", "-A", "-B", "-C"))), None)
                    given = given if plain is None else given[:plain] + given[plain + 1:]
                if name in ("grep", "rg"):
                    given = [x for i, x in enumerate(given) if not (i and given[i - 1] == "-e")]
                for x in given:
                    try:
                        count += any(y in ("/", "//") for y in _expand(x, []))
                    except (_TooMany, RecursionError):
                        count += 1
        command = []
    return count


def _paths_in(text: str, folder: Path) -> list[Path]:
    """The paths a command or a file argument names that are not under ``folder``."""
    text = re.sub(r"\$\{HOME\}|\$HOME\b", "~", text)
    text = re.sub(r"""(?<=[{,])(["'])([^"'\s{},]*)\1(?=[,}])""", r"\2", text)  # {"a","b"}
    text = re.sub(r"""(?<=[\w.\-*?/])\[[^\[\]\s'"/,]+\](?=[\w.\-*?/])""", "x", text)  # a[12]/b is one path
    out = [Path("/")] * _root_named(text)
    # "$d"/*.txt, ${d}/*, $(pwd)/*.py: files under a directory the command works
    # out, not under the root; what stands inside $( ) is still judged
    text = re.sub(r"""(\$\([^()]*\)["']?|\$\{\w+\}["']?|\$\w+["'])/(?=[\w.\-]*[*?][\w.\-*?]*(?:[\s'";|&()<>]|$))""",
                  r"\1 ./", text)
    for word in re.split(r"""[\s'"`;|&()<>=\[\]]+""", text):
        for token in _words_of(word):
            if not (token.startswith(("/", "~")) or ".." in token.split("/")) or token in ("/", "//"):
                continue
            # up to the first wildcard, and also as written: ``*/..`` leads on
            cut = token.split("*")[0].split("?")[0] or "/"
            for name in [cut] + ([token] if cut != token and ".." in token.split("/") else []):
                path = Path(os.path.normpath(os.path.join(folder, os.path.expanduser(name))))
                if path != folder and folder not in path.parents:
                    out.append(path)
                    break
    return out


def touched(events: list[dict], folder: Path, forbidden: list[Path]) -> dict:
    """``{outside, blocked, forbidden}``: how many paths outside ``folder`` the
    session's tool calls name, how many of those calls were refused, and how
    many of the others are (or hold) a place no session may read."""
    calls, refused = [], set()
    for e in events:
        if not isinstance(e, dict):
            continue
        content = (e.get("message") or {}).get("content") if e.get("type") in ("assistant", "user") else None
        for part in content if isinstance(content, list) else []:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "tool_use":
                given = {k: v for k, v in (part.get("input") or {}).items()
                         if k not in ("content", "old_string", "new_string", "description")
                         and not (k == "pattern" and part.get("name") == "Grep")}
                named = list(_strings(given))
                if part.get("name") != "Bash":  # a whole argument is a path: ``/`` too
                    named += ["ls /" for t in named if t in ("/", "//")]
                calls.append((part.get("id"), named))
            if part.get("type") == "tool_result" and part.get("is_error") and re.search(
                    r"(?i)denied|permission|not permitted|outside", json.dumps(part.get("content"))):
                refused.add(part.get("tool_use_id"))
        if e.get("type") == "result":
            refused |= {d.get("tool_use_id") for d in e.get("permission_denials") or []}
        item = e.get("item")
        if e.get("type") == "item.completed" and isinstance(item, dict):  # codex
            if item.get("type") == "command_execution":
                calls.append((item.get("id"), [str(item.get("command", ""))]))
            elif item.get("type") == "file_change":
                calls.append((item.get("id"), [str(c.get("path", "")) for c in item.get("changes") or []]))
            elif item.get("type") in ("mcp_tool_call", "web_search"):
                calls.append((item.get("id"), ["/"]))
                calls.append((item.get("id"), [str(folder.parent)]))  # no such call is allowed at all
    counts = {"outside": 0, "blocked": 0, "forbidden": 0}
    for key, texts in calls:
        for path in [p for t in texts for p in _paths_in(t, folder)]:
            counts["outside"] += 1
            if key in refused:
                counts["blocked"] += 1
            elif any(path == f or f in path.parents or path in f.parents for f in forbidden):
                counts["forbidden"] += 1
    return counts


# -- the run -------------------------------------------------------------------

class Run:
    def __init__(self, args):
        self.args = args
        self.root = args.folder.resolve()
        self.private = self.root / "private"
        self.writer, self.reviewer, self.reader = (self.root / n for n in ("writer", "reviewer", "reader"))
        self.plan, self.set, self.corpus = self.root / "plan", self.root / "set", self.root / "corpus"
        self.sessions = self.root / "sessions"
        self.child = None

    # -- saying ----------------------------------------------------------------
    def say(self, text: str) -> None:
        line = f"{dt.datetime.now():%m-%d %H:%M:%S} {text}"
        print(line, flush=True)
        with (self.root / "log.txt").open("a", encoding="utf-8") as out:
            out.write(line + "\n")

    def save(self) -> None:
        _write_json(self.private / "state.json", self.state)

    # -- setting up ------------------------------------------------------------
    def open(self):
        args = self.args
        if self.root == _REPO or _REPO in self.root.parents:
            raise Stop("the folder may not be inside the repository")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        for folder in (self.private, self.sessions, self.root / "tmp"):
            folder.mkdir(mode=0o700, exist_ok=True)
        self.lock = (self.private / "lock").open("w")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Stop("another run holds this folder") from None
        mode = {"practice": args.practice, "subset": args.subset, "background": args.background,
                "seeds": [args.plan_seed, args.table_seed] if args.practice else None}
        self.state = _read_json(self.private / "state.json")
        if self.state is None:
            if (self.root / "writer").exists():
                raise Stop("the folder holds a set but no state")
            self.state = {"mode": mode, "stage": "plan", "round": 0, "draws": 0, "refused": 0, "sessions": 0,
                          "checked": [], "poisoned": None, "open": None}
            self.save()
        if self.state["mode"] != mode:
            raise Stop("the folder was started with other options: give the same command again")

    def preflight(self):
        frozen = [str((_HERE / f).relative_to(_REPO)) for f in FROZEN]
        diff = subprocess.run(["git", "-C", str(_REPO), "diff", "--quiet", FROZEN_AT, "--", *frozen])
        if diff.returncode != 0:
            raise Stop(f"the frozen tools differ from {FROZEN_AT}")
        self.versions = {}
        for name, program in (("claude", self.args.claude), ("codex", self.args.codex)):
            out = subprocess.run([program, "--version"], capture_output=True, text=True, env=self.env(), timeout=60)
            if out.returncode != 0:
                raise Stop(f"{name} does not run")
            self.versions[name] = out.stdout.strip()
        login = subprocess.run([self.args.codex, "login", "status"], capture_output=True, text=True, env=self.env(),
                               timeout=60)
        if "Logged in using ChatGPT" not in login.stdout + login.stderr:
            raise Stop("codex is not signed in with a ChatGPT account")
        if self.args.new_credit_baseline:
            self.state.pop("credits", None)
            self.say("the credit balance of now is taken as the start")
        self.check_credits(self.limits())

    def env(self) -> dict:
        """The environment without any provider key or host setting."""
        drop = re.compile(r"^(ANTHROPIC|OPENAI|CODEX|CLAUDE|AZURE|AWS|GOOGLE|VERTEX|BEDROCK)|_API_KEY$|_AUTH_TOKEN$")
        keep = ("CLAUDE_CODE_OAUTH_TOKEN",)  # a subscription sign-in, not a key
        env = {k: v for k, v in os.environ.items() if k in keep or not drop.search(k)}
        env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
        env["CLAUDE_CODE_DISABLE_FILE_CHECKPOINTING"] = "1"  # no backups of written files
        env["CLAUDE_CODE_SKIP_PROMPT_HISTORY"] = "1"
        env["CLAUDE_CODE_TMPDIR"] = str(self.root / "tmp")  # command output stays in the sealed folder
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    def forbidden(self, role: str) -> list[Path]:
        home = Path.home()
        places = [_REPO, home / "MAEDA", home / "MAEDA-v1-best", home / "agentic-data-cleaner-v2",
                  home / "maeda-dabstep", home / "maeda-integration-control", home / ".claude", home / ".codex",
                  home / "eventbench2-writing-pilot"]
        places += [self.root / n for n in ("private", "plan", "set", "writer", "reviewer", "reader", "corpus",
                                           "sessions", "log.txt", "manifest.json", "set_manifest.json") if n != role]
        return places

    # -- the codex account -------------------------------------------------------
    def read_limits_once(self) -> dict | None:
        """``account/rateLimits/read`` of codex's app server: no model runs."""
        try:
            server = subprocess.Popen([self.args.codex, "app-server", "--forced-login-method", "chatgpt"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      text=True, errors="replace", env=self.env(), start_new_session=True)
        except OSError:
            return None

        def end():
            try:
                os.killpg(server.pid, signal.SIGKILL)
            except OSError:
                pass

        def send(message):
            server.stdin.write(json.dumps(message) + "\n")
            server.stdin.flush()

        clock = threading.Timer(60, end)
        clock.daemon = True
        clock.start()
        try:
            send({"id": 1, "method": "initialize",
                  "params": {"clientInfo": {"name": "eb2-driver", "version": "1"}}})
            for line in server.stdout:
                message = json.loads(line)
                if message.get("id") == 1 and "result" in message:
                    send({"method": "initialized"})
                    send({"id": 2, "method": "account/rateLimits/read"})
                elif message.get("id") in (1, 2):
                    return message.get("result") if message.get("id") == 2 else None
        except (OSError, ValueError, AttributeError):
            return None
        finally:
            clock.cancel()
            end()
            server.wait()
        return None

    @staticmethod
    def parse_limits(result) -> dict | None:
        """The windows, whether the plan says stop, and the credit balance; None
        if any of it cannot be told."""
        try:
            main = result["rateLimits"]
            buckets = [main, *(result.get("rateLimitsByLimitId") or {}).values()]
            windows = [(int(w["usedPercent"]), w.get("resetsAt")) for b in buckets
                       for w in (b.get("primary"), b.get("secondary")) if w]
            credits = main["credits"]
            if not windows or credits["unlimited"]:
                return None
            if credits.get("balance") is None and credits["hasCredits"]:
                return None
            balance = Decimal(credits.get("balance") or "0")
            reached = any(b.get("rateLimitReachedType") or b.get("spendControlReached") for b in buckets)
            return {"windows": windows, "balance": balance,
                    "reached": bool(reached) or result.get("ordinaryUsageAllowed") is False,
                    "short": (main.get("primary") or {}).get("usedPercent"),
                    "long": (main.get("secondary") or {}).get("usedPercent")}
        except (KeyError, TypeError, ValueError, AttributeError, ArithmeticError):
            return None

    def limits(self) -> dict:
        for attempt in range(LIMIT_READS):
            if attempt:
                time.sleep(self.args.poll / 3)
            found = self.parse_limits(self.read_limits_once())
            if found:
                return found
        raise Stop("the limits of the codex account cannot be read")

    def check_credits(self, limits: dict) -> None:
        seen = self.state.get("credits")
        if seen is not None and limits["balance"] < Decimal(seen):
            raise Stop("codex credits were used; the run stops")
        self.state["credits"] = str(limits["balance"])  # the highest seen: a top-up is watched too
        self.save()

    def codex_guard(self) -> dict:
        """Waits until a codex session may start."""
        while True:
            found = self.limits()
            self.check_credits(found)
            full = [reset for used, reset in found["windows"] if used >= WAIT_AT]
            if not full and not found["reached"]:
                return found
            resets = [r for r in full if isinstance(r, (int, float))]
            self.wait(max(resets) if resets else None)

    def watch(self, over: threading.Event) -> None:
        """While a codex session runs: ends it at the first credit spent, near a
        full window, or when the limits can no longer be read."""
        blind = 0
        while not over.wait(self.args.watch):
            found = self.parse_limits(self.read_limits_once())
            blind = 0 if found else blind + 1
            if over.is_set():
                return
            if found and found["balance"] < Decimal(self.state["credits"]):
                self.cut = "credits"
            elif found and (found["reached"] or max(u for u, _ in found["windows"]) >= CUT_AT):
                self.cut = "limit"
            elif blind >= LIMIT_READS:
                self.cut = "blind"
            else:
                continue
            self.kill_child()
            return

    # -- what claude keeps of its own --------------------------------------------
    def copies_kept(self, folder: Path, events: list, since: float) -> int:
        """Files claude wrote under ``~/.claude`` for this session: counted, never
        opened or removed."""
        home = Path.home() / ".claude"
        places = [home / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(folder))]
        places += [home / kind / str(e["session_id"]) for e in events if isinstance(e, dict)
                   and e.get("subtype") == "init" and e.get("session_id") for kind in ("file-history", "tasks")]
        found = set()
        for place in places:
            try:
                found |= {p for p in place.rglob("*") if p.is_file() and p.stat().st_mtime >= since - 1}
            except OSError:
                pass
        return len(found)

    # -- tools -----------------------------------------------------------------
    def tool(self, script: str, *args, counts: bool = False) -> int:
        """Runs one repository tool. Its output goes to the sealed log; with
        ``counts``, lines that are a name and a number are also said."""
        out = subprocess.run([sys.executable, str(_HERE / script), *map(str, args)], capture_output=True, text=True,
                             cwd=_REPO)
        with (self.private / "tools.log").open("a", encoding="utf-8") as log:
            log.write(f"== {script} -> {out.returncode}\n{out.stdout}{out.stderr}")
        if counts:
            for line in out.stdout.splitlines():
                if _COUNT.match(line):
                    self.say(f"  {line}")
        return out.returncode

    def need(self, step: str, script: str, *args, counts: bool = False) -> None:
        if self.tool(script, *args, counts=counts) != 0:
            raise Stop(f"{step} failed; what the tool said is in the sealed log")

    def question_args(self) -> list:
        extra = ["--subset", self.args.subset] if self.args.subset else []
        if self.args.background is not None:
            extra += ["--background", self.args.background]
        return ["--plan", self.plan / "plan.json", "--out", self.set, *extra]

    def final_check(self, out: Path) -> bool:
        if out.exists():
            shutil.rmtree(out)
        return self.tool("writing/check_corpus.py", "--drafts", self.writer / "drafts", "--slots",
                         self.writer / "slot_data.json", "--out", out, "--redact") == 0

    def build(self, folders: list[Path], make, then=lambda: None) -> None:
        """A step that writes into session folders, done whole or not at all: a
        kill in the middle leaves backups, and ``restore`` puts them back.
        ``then`` changes the state in the same save that closes the step."""
        backup = self.private / "backup"
        shutil.rmtree(backup, ignore_errors=True)
        backup.mkdir()
        for folder in folders:
            if folder.exists():
                shutil.copytree(folder, backup / folder.name)
        self.state["open"] = [f.name for f in folders]
        self.save()
        try:
            make()
            then()
        except BaseException:
            self.restore()
            raise
        self.state["open"] = None
        self.save()

    def restore(self) -> None:
        for name in self.state["open"] or []:
            shutil.rmtree(self.root / name, ignore_errors=True)
            if (self.private / "backup" / name).exists():
                shutil.copytree(self.private / "backup" / name, self.root / name)
        self.state["open"] = None
        self.save()

    # -- sessions --------------------------------------------------------------
    def settings(self, role: str) -> dict:
        deny = [f"{tool}(//{str(p).lstrip('/')}{suffix})" for p in self.forbidden(role) for tool in ("Read", "Edit")
                for suffix in ("", "/**")]
        deny += [f"Edit(./{name})" for name in PROTECTED[role]]
        return {"permissions": {"defaultMode": "dontAsk", "deny": deny,
                                "allow": ["Read(./**)", "Edit(./**)", "Glob", "Grep",
                                          "Bash(python3 check_corpus.py:*)"]},
                "sandbox": {"enabled": True, "failIfUnavailable": True, "autoAllowBashIfSandboxed": False,
                            "allowUnsandboxedCommands": False,
                            "filesystem": {"denyRead": [str(p) for p in self.forbidden(role)]}},
                "autoMemoryEnabled": False, "fileCheckpointingEnabled": False,
                "bashOutputMaxChars": OUTPUT_CHARS}

    def command(self, role: str, prompt: str) -> list[str]:
        if role == "writer":
            settings = self.private / "writer_settings.json"
            _write_json(settings, self.settings(role))
            return [self.args.claude, "-p", prompt, "--model", CLAUDE_MODEL, "--safe-mode", "--restricted",
                    "--tools", "Read,Write,Edit,Glob,Grep,Bash", "--strict-mcp-config", "--disable-slash-commands",
                    "--settings", str(settings), "--permission-mode", "dontAsk", "--permission-prompts", "none",
                    "--output-format", "stream-json", "--verbose", "--no-session-persistence"]
        return [self.args.codex, "exec", "--json", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
                "--ephemeral", "--no-read-memories", "--no-subagents", "--web-search", "disabled", "-s",
                "workspace-write", "-m", CODEX_MODEL, "--effort", CODEX_EFFORT, "-c",
                'forced_login_method="chatgpt"', "-C", str(self.root / role), prompt]

    def kill_child(self) -> None:
        if self.child and self.child.poll() is None:
            try:
                os.killpg(self.child.pid, signal.SIGKILL)
            except OSError:
                pass

    def kill_orphan(self) -> None:
        """A session this driver started and that outlived it."""
        path = self.private / "child.json"
        row = _read_json(path)
        if not row:
            return
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(row["pid"])], capture_output=True, text=True)
        if out.stdout.strip() and out.stdout.strip() == row["started"]:
            try:
                os.killpg(row["pid"], signal.SIGKILL)
                self.say("stopped a session left over from the last run")
            except OSError:
                pass
        path.unlink()

    def session(self, role: str, prompt: str) -> tuple[str, float | None]:
        """One session in ``role``'s folder: ``("ok" | "limit" | "failed", reset time)``."""
        folder = self.root / role
        self.state["sessions"] += 1
        name = f"{self.state['sessions']:04d}-{role}.jsonl"
        self.state["pending"] = {"transcript": name, "role": role, "protected": _hashes(folder, PROTECTED[role])}
        self.save()
        transcript, errors = self.sessions / name, self.sessions / (name + ".err")
        transcript.touch()
        stop_now, self.cut, since = None, None, time.time()
        over, watcher = threading.Event(), None
        with errors.open("w") as err, transcript.open("w", encoding="utf-8") as keep:
            self.child = subprocess.Popen(self.command(role, prompt), cwd=folder, env=self.env(), text=True,
                                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err,
                                          start_new_session=True, errors="replace")
            started = subprocess.run(["ps", "-o", "lstart=", "-p", str(self.child.pid)], capture_output=True,
                                     text=True).stdout.strip()
            _write_json(self.private / "child.json", {"pid": self.child.pid, "started": started})
            clock = threading.Timer(SESSION_SECONDS, self.kill_child)
            clock.daemon = True
            clock.start()
            if role != "writer":
                watcher = threading.Thread(target=self.watch, args=(over,), daemon=True)
                watcher.start()
            try:
                for line in self.child.stdout:
                    keep.write(line)
                    keep.flush()
                    stop_now = stop_now or (self.must_stop(line) if role == "writer" else None)
                    if stop_now:
                        self.kill_child()
                code = self.child.wait()
            finally:
                over.set()
                clock.cancel()
                self.kill_child()
                if watcher:
                    watcher.join(timeout=90)
        (self.private / "child.json").unlink(missing_ok=True)
        self.check_session()
        if role == "writer":
            self.say(f"  files claude kept under ~/.claude: {self.copies_kept(folder, _lines(transcript), since)}")
        if stop_now:
            raise Stop(stop_now)
        if self.cut == "credits":
            raise Stop("codex credits were used; the run stops")
        if self.cut == "blind":
            raise Stop("the limits of the codex account cannot be read")
        if self.cut == "limit":
            return "limit", None
        return self.outcome(role, code, _lines(transcript), errors.read_text(errors="replace"))

    @staticmethod
    def must_stop(line: str) -> str | None:
        """Read from a claude session as it runs: things that end the whole run."""
        try:
            e = json.loads(line)
        except ValueError:
            return None
        if e.get("type") == "system" and e.get("subtype") == "init":
            if e.get("apiKeySource", "none") != "none":
                return "claude would bill an API key"
            if e.get("model") and not str(e["model"]).startswith(CLAUDE_MODEL):
                return "claude runs another model than asked"
            if e.get("mcp_servers") or set(e.get("tools") or []) & {"Agent", "Task", "WebFetch", "WebSearch"}:
                return "claude has tools or servers that a writer may not have"
        if e.get("type") == "rate_limit_event" and (e.get("rate_limit_info") or {}).get("isUsingOverage"):
            return "claude would use paid extra usage"
        return None

    def outcome(self, role: str, code: int, events: list, errors: str) -> tuple[str, float | None]:
        said, reset, finished = [errors] if code else [], None, False
        for e in events:
            if not isinstance(e, dict):
                continue
            kind = e.get("type")
            if kind == "rate_limit_event":
                info = e.get("rate_limit_info") or {}
                if info.get("status") == "rejected":
                    reset = info.get("resetsAt")
                    said.append("usage limit")
            elif kind == "result":
                finished = not e.get("is_error")
                if e.get("is_error"):
                    said.append(f"{e.get('result')} {e.get('errors')}")
            elif kind in ("error", "turn.failed"):
                said.append(json.dumps(e.get("error") or e.get("message")))
            elif kind == "turn.completed":
                finished = True
        if code == 0 and finished:
            return "ok", None
        text = "\n".join(said)
        if _LIMIT.search(text) and not re.search(r"(?i)spend limit", text):
            return "limit", reset
        if _BILLING.search(text):
            raise Stop(f"{'claude' if role == 'writer' else 'codex'} speaks of billing or an API key")
        return "failed", None

    def check_session(self) -> None:
        """The last session's transcript and protected files, also after a kill."""
        pending = self.state.get("pending")
        if not pending:
            return
        role, folder = pending["role"], self.root / pending["role"]
        counts = touched(_lines(self.sessions / pending["transcript"]), folder, self.forbidden(role))
        changed = _hashes(folder, PROTECTED[role]) != pending["protected"]
        self.say(f"  paths outside the folder: {counts['outside']}, refused: {counts['blocked']}, "
                 f"forbidden: {counts['forbidden']}; protected files changed: {int(changed)}")
        if counts["forbidden"]:
            self.state["poisoned"] = "a session read outside its folder"
        elif changed:
            self.state["poisoned"] = "a session changed a file it may not write"
        self.state["pending"] = None
        self.save()
        if self.state["poisoned"]:
            self.state["stopped"] = dict(pending, changed=changed)  # what --recheck judges again
            self.save()
            raise Stop(self.state["poisoned"])

    # -- a wrong stop ------------------------------------------------------------
    def stopped_session(self) -> dict:
        """The session the run stopped at, with what is known of its protected
        files: their hashes before it, or, for a stop of an earlier version of
        this driver, which kept none, the line it logged then."""
        if self.state.get("stopped"):
            return self.state["stopped"]
        found = list(self.sessions.glob(f"{self.state['sessions']:04d}-*.jsonl"))
        lines = (self.root / "log.txt").read_text(encoding="utf-8").splitlines()
        starts = [i for i, x in enumerate(lines) if re.search(rf"session {self.state['sessions']}$", x)]
        said = [m for x in lines[starts[-1]:] if (m := re.search(r"protected files changed: (\d)", x))] if starts else []
        if len(found) != 1 or not said:
            raise Stop("the stopped session cannot be told from the folder")
        return {"transcript": found[0].name, "role": found[0].stem.split("-", 1)[1], "protected": None,
                "changed": said[0][1] != "0"}

    def differs_from_source(self, role: str) -> bool:
        """The protected files against what they were made from. The findings
        and disputes, which only the builder writes, have no other source."""
        folder, written = self.root / role, self.writer / "out"
        same = lambda a, b: a.is_file() and b.is_file() and a.read_bytes() == b.read_bytes()
        brief = {"writer": ("BRIEF.md", "check_corpus.py"), "reviewer": ("REVIEW_BRIEF.md", "review_check.py"),
                 "reader": ("READ_BRIEF.md", "read_check.py")}[role]
        if not all(same(folder / n, _HERE / "writing" / n) for n in brief):
            return True
        if role == "writer":
            return not same(folder / "slot_data.json", self.set / "slot_data.json")
        if role == "reader":
            found = chain_blind.arrangements([(written, self.writer / "slot_data.json")])
            expected = {f"{a['id']}/{n}": p for a in found for n, p in a["documents"].items()}
            listed = [{k: a[k] for k in ("id", "name", "region", "month")} for a in found]
            top, told = folder / "documents", _read_json(folder / "arrangements.json") != listed
        else:
            expected = {p.name: p for p in (written / "corpus").glob("*.txt")}
            top, told = folder / "documents", not same(folder / "causes.json", written / "causes.json")
        present = {str(p.relative_to(top)) for p in top.rglob("*") if p.is_file()}
        return told or present != set(expected) or not all(same(top / n, p) for n, p in expected.items())

    def recheck(self) -> None:
        """Judges the stopped session again with the present code, and lifts the
        stop only if nothing forbidden is left and no protected file changed."""
        if self.state["poisoned"] != "a session read outside its folder":
            raise Stop("nothing to judge again" if not self.state["poisoned"] else
                       "this stop is not about a path: it stays")
        stopped = self.stopped_session()
        role, folder = stopped["role"], self.root / stopped["role"]
        counts = touched(_lines(self.sessions / stopped["transcript"]), folder, self.forbidden(role))
        changed = stopped["changed"] or self.differs_from_source(role) or (
            stopped["protected"] is not None and _hashes(folder, PROTECTED[role]) != stopped["protected"])
        self.say(f"recheck of session {self.state['sessions']}: paths outside the folder: {counts['outside']}, "
                 f"refused: {counts['blocked']}, forbidden: {counts['forbidden']}; "
                 f"protected files changed: {int(changed)}")
        lifted = not counts["forbidden"] and not changed
        self.state.setdefault("rechecks", []).append(
            {"when": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "session": self.state["sessions"], **counts,
             "changed": changed, "lifted": lifted, "driver_sha256": _sha(Path(__file__).resolve())})
        if lifted:
            self.state.update(poisoned=None, stopped=None)
        self.save()
        if not lifted:
            raise Stop("the stop stays")
        self.say("recheck: the stop is lifted; give the run command to go on")

    def wait(self, reset) -> None:
        seconds = self.args.poll
        if isinstance(reset, (int, float)) and reset > time.time():
            seconds = reset - time.time() + min(60, self.args.poll)
        self.say(f"usage limit: waiting {int(seconds // 60)} minutes")
        end = time.time() + seconds
        while time.time() < end:  # in pieces, so that a sleeping machine wakes on time
            time.sleep(min(30, end - time.time()))

    def until(self, step: str, role: str, done, prompt, recorded=lambda: None) -> None:
        """Sessions until ``done()``. A used-up limit is waited out; other
        sessions that change nothing are counted, and so are those after which
        ``recorded()``, what the role's own check has accepted, stays the same."""
        tries, total, last = 0, 0, recorded()
        while not done():
            if recorded() != last:
                total, last = 0, recorded()
            if total >= SESSIONS_AT_MOST:
                raise Stop(f"{step}: {SESSIONS_AT_MOST} sessions and nothing more recorded")
            before = _hashes(self.root / role)
            start = None if role == "writer" else self.codex_guard()
            self.say(f"{step}: session {self.state['sessions'] + 1}")
            result, reset = self.session(role, prompt())
            if start:
                end = self.limits()
                self.check_credits(end)
                if None not in (start["short"], start["long"], end["short"], end["long"]):
                    self.say(f"  codex windows rose by {end['short'] - start['short']} (5 hours) and "
                             f"{end['long'] - start['long']} (week) points")
            progressed = _hashes(self.root / role) != before
            self.say(f"  {result}, {'something' if progressed else 'nothing'} changed")
            if result == "limit":
                self.wait(reset)
                continue
            total += 1
            tries = 0 if progressed else tries + 1
            if tries >= TRIES_AT_MOST:
                raise Stop(f"{step}: {TRIES_AT_MOST} sessions without progress")
            if result == "failed" and not progressed:
                time.sleep(self.args.poll)  # an overloaded service gets time between the tries

    # -- stages ------------------------------------------------------------------
    def stage_plan(self) -> str:
        args = self.args
        seeds_file = self.private / "seeds.json"
        crashes = 0
        while True:
            seeds = _read_json(seeds_file)
            if seeds is None:
                if self.state["draws"] >= DRAWS_AT_MOST:
                    raise Stop(f"no plan passed in {DRAWS_AT_MOST} draws")
                if args.practice:
                    seeds = {"plan": args.plan_seed, "table": args.table_seed}
                else:
                    seeds = {k: SEED_LOW + secrets.randbelow(SEED_HIGH - SEED_LOW) for k in ("plan", "table")}
                _write_json(seeds_file, seeds)
                os.chmod(seeds_file, 0o600)
                self.state["draws"] += 1
                self.save()
            receipt = _read_json(self.plan / "receipt.json")
            if not (receipt and receipt.get("passed") and (self.plan / "plan.json").exists()):
                shutil.rmtree(self.plan, ignore_errors=True)
                self.say("plan: rendering")
                self.tool("event_slots.py", "--split", "test", "--seed", seeds["plan"], "--table-seed",
                          seeds["table"], "--out", self.plan)
                receipt = _read_json(self.plan / "receipt.json")
            if receipt is None:
                crashes += 1
                if crashes >= TRIES_AT_MOST:
                    raise Stop("the plan tool does not run; see the sealed log")
                continue
            shutil.rmtree(self.set, ignore_errors=True)
            if receipt.get("passed") and self.tool("formal_questions.py", *self.question_args()) == 0:
                self.say(f"plan: passed; draws refused: {self.state['refused']}")
                return "package"
            if args.practice:
                raise Stop("the practice seed or subset is refused")
            self.state["refused"] += 1
            self.say(f"plan: refused by the plan rules, drawing again ({self.state['refused']})")
            shutil.rmtree(self.plan, ignore_errors=True)
            seeds_file.unlink()
            self.save()

    def stage_package(self) -> str:
        def make():
            shutil.rmtree(self.writer, ignore_errors=True)
            self.need("package", "formal_questions.py", *self.question_args(), "--package", self.writer, counts=True)
        self.build([self.writer], make)
        return "write"

    def batches(self) -> tuple[int, int]:
        total = len(_read_json(self.writer / "slot_data.json")["batches"])
        try:
            done = len(_read_json(self.writer / "progress.json", {}).get("done", []))
        except (ValueError, AttributeError):
            done = 0
        return done, total

    def near_copies(self) -> None:
        if (self.writer / "drafts").exists():
            self.need("near-copy check", "formal_questions.py", "--drafts", self.writer / "drafts")

    def stage_write(self) -> str:
        done, total = self.batches()
        while done < total:
            self.say(f"writing: batches recorded {done} of {total}")
            goal = done + 1
            self.until(f"batch {goal} of {total}", "writer", lambda: self.batches()[0] >= goal, lambda: WRITE_ONE)
            self.near_copies()
            done, total = self.batches()
        self.say(f"writing: batches recorded {done} of {total}")
        self.until("final check", "writer", lambda: self.final_check(self.writer / "out"), lambda: WRITE_ON)
        return "review_build"

    def stage_review_build(self) -> str:
        self.build([self.reviewer], lambda: self.need(
            "reviewer's folder", "formal_questions.py", *self.question_args(), "--written", self.writer / "out",
            "--review", self.reviewer, counts=True))
        return "review"

    def stage_review(self) -> str:
        def finished():
            review = review_check.Review(self.reviewer)
            return review.next()[0] == "nothing" and not review.problems and not review.finding_problems()
        def recorded():
            path = self.reviewer / "verdicts.jsonl"
            return _read_json(self.reviewer / "progress.json"), len(_lines(path))

        self.until(f"review round {self.state['round']}", "reviewer", finished, lambda: REVIEW, recorded)
        return "chain_build"

    def chains(self) -> bool:
        return any(s.get("chains") for s in _read_json(self.writer / "slot_data.json")["slots"])

    def source(self) -> list:
        return ["--written", self.writer / "out", self.writer / "slot_data.json"]

    def stage_chain_build(self) -> str:
        if not self.chains():
            return "carry"
        self.build([self.reader], lambda: self.need(
            "reader's folder", "chain_blind.py", "--make", self.reader, *self.source(), counts=True))
        return "chain_read"

    def stage_chain_read(self) -> str:
        def finished():
            reading = read_check.Reading(self.reader)
            return not reading.pending() and not reading.problems
        self.until(f"blind reading round {self.state['round']}", "reader", finished, lambda: READ,
                   lambda: _read_json(self.reader / "progress.json"))
        return "carry"

    def stage_carry(self) -> str:
        def make():
            if self.chains():
                self.need("comparison", "chain_blind.py", "--compare", self.reader, *self.source(), "--review",
                          self.reviewer, counts=True)
            self.need("carrying the findings", "formal_questions.py", "--findings", self.reviewer, "--written",
                      self.writer / "out", counts=True)

        def then():  # saved with the step: carrying twice would find nothing and pass for a clean round
            carried = len(_read_json(self.writer / "carried.json")["last"])
            self.say(f"findings for the writer: {carried}")
            if not carried:
                self.state["stage"] = "finish"
            elif self.state["round"] >= ROUNDS_AT_MOST:
                self.state.update(stage="halted", left=carried)
            else:
                self.state.update(stage="respond", round=self.state["round"] + 1)

        self.build([self.reviewer, self.writer], make, then)
        return self.state["stage"]

    def stage_halted(self) -> str:
        raise Stop(f"findings remain after {ROUNDS_AT_MOST} rounds: {self.state['left']}; the user decides")

    def stage_respond(self) -> str:
        def finished():
            return (self.tool("writing/check_corpus.py", "--drafts", self.writer / "drafts", "--slots",
                              self.writer / "slot_data.json", "--responses", "--redact") == 0
                    and self.final_check(self.writer / "out"))
        self.until(f"answers, round {self.state['round']}", "writer", finished, lambda: WRITE_ON)
        self.near_copies()
        return "review_build"

    def stage_finish(self) -> str:
        shutil.rmtree(self.corpus, ignore_errors=True)
        self.near_copies()
        slots = self.set / "slot_data.json"
        # A trial of a few slots cannot hold the whole set's figures, which adding
        # the public background documents checks: it goes without them.
        pool = [] if self.args.subset else ["--pool", _HERE / "dev"]
        self.need("corpus", "writing/check_corpus.py", "--drafts", self.writer / "drafts", "--slots", slots, *pool,
                  "--out", self.corpus, "--redact")
        self.need("final check", "writing/check_corpus.py", "--built", self.corpus, "--slots", slots, "--redact")
        self.need("questions", "formal_questions.py", *self.question_args(), "--written", self.corpus, "--data",
                  self.plan / "sales_data.csv")
        specs, truth = (self.set / n for n in ("question_specs.jsonl", "truth.jsonl"))
        documents = len(list((self.corpus / "corpus").glob("*.txt")))
        files = [slots, specs, truth, self.plan / "sales_data.csv", self.plan / "sales_data_clean.csv",
                 *sorted(p for p in self.corpus.rglob("*") if p.is_file())]
        tools = [p for f in FROZEN for p in (sorted((_HERE / f).glob("*")) if (_HERE / f).is_dir() else [_HERE / f])
                 if p.is_file()] + [Path(__file__).resolve()]
        commit = subprocess.run(["git", "-C", str(_REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
        _write_json(self.root / "manifest.json", {
            "practice": self.args.practice, "made": f"{dt.datetime.now():%Y-%m-%d %H:%M}",
            "tools": {"frozen_at": FROZEN_AT, "commit": commit.stdout.strip(), "claude": self.versions["claude"],
                      "codex": self.versions["codex"], "writer_model": CLAUDE_MODEL, "review_model": CODEX_MODEL,
                      "review_effort": CODEX_EFFORT, "python": sys.version.split()[0]},
            "counts": {"documents": documents, "questions": len(_lines(specs)), "sessions": self.state["sessions"],
                       "rounds": self.state["round"], "draws_refused": self.state["refused"],
                       "near_copies_of_development_documents": 0},
            "files": {str(p.relative_to(self.root)): _sha(p) for p in files},
            "tool_files": {str(p.relative_to(_REPO)): _sha(p) for p in tools}})
        if not re.fullmatch(r"[0-9a-f]{40}", commit.stdout.strip()):
            raise Stop("the commit of the tools cannot be read")
        named = {"questions": specs, "truth": truth, "table": self.plan / "sales_data.csv",
                 "labels": self.corpus / "labels.jsonl"}
        _write_json(self.root / "set_manifest.json", {  # read by maeda-dabstep's formal_events.py fill
            "tools_commit": commit.stdout.strip(),
            "files": {k: {"path": str(p.relative_to(self.root)), "sha256": _sha(p)} for k, p in named.items()}})
        self.say(f"documents: {documents}; questions: {len(_lines(specs))}; nearly a development document: 0")
        return "done"

    def run(self) -> None:
        if self.state["poisoned"]:
            raise Stop(f"stopped for good earlier: {self.state['poisoned']}")
        self.kill_orphan()
        self.check_session()
        if self.state["open"]:
            self.restore()
        if self.state["stage"] != "done":
            self.preflight()
        while self.state["stage"] != "done":
            stage = self.state["stage"]
            self.say(f"stage: {stage.replace('_', ' ')}")
            self.state["stage"] = getattr(self, f"stage_{stage}")()
            self.save()
        self.say(f"passed: the set is made; sessions: {self.state['sessions']}, rounds: {self.state['round']}")


def status(run: Run) -> int:
    state = _read_json(run.private / "state.json")
    if state is None:
        print("nothing started")
        return 0
    lock = run.private / "lock"
    running = False
    if lock.exists():
        with lock.open("r") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                running = True
    print(f"{'running' if running else 'not running'}; stage: {state['stage'].replace('_', ' ')}; round: "
          f"{state['round']}; sessions: {state['sessions']}; draws refused: {state['refused']}")
    if (run.writer / "slot_data.json").exists():
        done, total = run.batches()
        print(f"batches recorded: {done} of {total}")
    log = run.root / "log.txt"
    if log.exists():
        print("\n".join(log.read_text(encoding="utf-8").splitlines()[-8:]))
    return 0


def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--recheck", action="store_true",
                    help="after a stop for a path read: judge that session again with the present code")
    ap.add_argument("--practice", action="store_true", help="a published seed, not the formal set")
    ap.add_argument("--plan-seed", type=int)
    ap.add_argument("--table-seed", type=int)
    ap.add_argument("--subset", help="practice: comma-separated slots")
    ap.add_argument("--background", type=int, help="practice: background documents with --subset")
    ap.add_argument("--claude", default=CLAUDE)
    ap.add_argument("--codex", default=CODEX)
    ap.add_argument("--poll", type=float, default=900, help="seconds between tries at a used-up limit")
    ap.add_argument("--watch", type=float, default=60, help="seconds between looks at a running codex session")
    ap.add_argument("--new-credit-baseline", action="store_true",
                    help="only on the user's word: take the codex credit balance of now as the start")
    args = ap.parse_args(argv)
    practice_only = (args.plan_seed, args.table_seed, args.subset, args.background)
    if not args.status:
        if not args.practice and any(x is not None for x in practice_only):
            ap.error("seeds and subsets are for --practice: the formal set draws its own")
        if args.practice and (args.plan_seed is None or args.table_seed is None
                              or not 0 < args.plan_seed < SEED_LOW or not 0 < args.table_seed < SEED_LOW):
            ap.error("--practice needs a published --plan-seed and --table-seed")
    return args


def main(argv=None) -> int:
    args = parse(argv)
    run = Run(args)
    if args.status:
        return status(run)

    def ended(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, ended)
    signal.signal(signal.SIGHUP, ended)
    try:
        if args.recheck and not (run.private / "state.json").exists():
            print("nothing to judge again")
            return 1
        run.open()
        run.recheck() if args.recheck else run.run()
        return 0
    except Stop as stop:
        run.say(f"stopped: {stop}") if run.root.exists() else print(f"stopped: {stop}")
        return 1
    except KeyboardInterrupt:
        run.kill_child()
        print("interrupted: give the same command again to go on")
        return 130
    except Exception as error:  # its text may hold content: it goes to the sealed folder only
        run.kill_child()
        try:
            (run.private / "driver_error.log").write_text(traceback.format_exc(), encoding="utf-8")
            run.say(f"stopped: an error of kind {type(error).__name__}; the details are in the sealed folder")
        except OSError:
            print(f"stopped: an error of kind {type(error).__name__}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
