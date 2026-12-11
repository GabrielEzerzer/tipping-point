from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import strays

DESCRIPTION = """\
Local gate: run every leg independently and judge each from its own evidence.

Run as `uv run python harness/gate.py [--leg NAME ...]`.

A leg is GREEN only when its exit code is 0 AND its own summary evidence is positive.
Every leg always runs; the gate exits nonzero if any leg is RED. Stdlib only.

A leg still running at its limit is hung: it is killed with its whole process tree and judged RED,
and the gate goes on, so that a hang in a background shell still ends in a last line and a record.

The cargo legs cover only the root workspace's members; test_gate fails engine/ or any crate
under harness/ that is outside it.

The pytest leg runs the real-engine tests on the store binary the cargo-test leg builds: it sets
TP_STORE_BIN to target/debug/store (store.exe on Windows) unless TP_STORE_BIN is set already. Run
cargo-test first, as the whole gate does; without that binary those tests fail.

On a shared laptop: the gate kills strays (strays.py) as it starts and ends, cargo builds
on half the logical cores unless CARGO_BUILD_JOBS is set, every leg starts at BelowNormal priority
on Windows, and the record says how busy the CPU was at the start.

TP_GATE_PRIORITY=normal starts the legs at Normal instead (belownormal, the default, is the other
value; anything else is refused; the classes are Windows', so elsewhere it changes nothing). Use it
for a dedicated gate run on a machine you control: at BelowNormal, a data job or another session
running at Normal can starve the gate's timing tests (api_load) red, while at Normal the gate
takes its share from whatever else is running.
"""

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "harness" / "out"
JUNIT = OUT / "pytest-junit.xml"


@dataclass(frozen=True)
class Verdict:
    green: bool
    source: str  # the evidence line the verdict was judged on, or the reason it is red


# ---------------------------------------------------------------- pure verdict functions


def _last_line(output: str) -> str:
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    return lines[-1] if lines else "(no output)"


def judge_missing_tool(tool: str) -> Verdict:
    return Verdict(False, f"tool not found on PATH: {tool}")


def judge_hung(limit: float, killed: str) -> Verdict:
    return Verdict(False, f"hung: still running at its {limit:g}s limit; {killed}")


def judge_cargo_fmt(returncode: int, output: str) -> Verdict:
    if "Diff in" in output:
        return Verdict(False, next(ln for ln in output.splitlines() if "Diff in" in ln).strip())
    if returncode != 0:
        return Verdict(False, f"exit {returncode}: {_last_line(output)}")
    return Verdict(True, "no diff reported")


_CARGO_ERROR = re.compile(r"^(error|warning)(\[\w+\])?:", re.MULTILINE)


def judge_clippy(returncode: int, output: str) -> Verdict:
    marker = _CARGO_ERROR.search(output)
    if marker:
        line = output[marker.start() :].splitlines()[0]
        return Verdict(False, line.strip())
    if returncode != 0:
        return Verdict(False, f"exit {returncode}: {_last_line(output)}")
    finished = [ln.strip() for ln in output.splitlines() if ln.strip().startswith("Finished")]
    if not finished:
        return Verdict(False, "no 'Finished' line from cargo")
    return Verdict(True, finished[-1])


_TEST_RESULT = re.compile(
    r"test result: (?P<status>\w+)\. (?P<passed>\d+) passed; (?P<failed>\d+) failed"
)
# The line cargo prints above each test binary's output: "Running unittests src\lib.rs (...)",
# "Running tests\smoke.rs (...)", "Doc-tests engine".
_TEST_HEADER = re.compile(r"^\s*(?:Running (?P<binary>.+?)|(?P<doctests>Doc-tests \S+))\s*$")
# A check a passing test skipped and said so on a line of its own, past libtest's capture
# (api_load's latency bound on a loaded machine, #60): counted, never passed silently.
_SKIPPED = re.compile(r"^SKIPPED: \S")


def judge_cargo_test(returncode: int, output: str) -> Verdict:
    """Credit each 'test result:' line to the cargo header above it. Every binary must report
    ok, and every test binary except doc-tests must pass >=1 test: headers name binaries, not
    crates, so any exemption would let a crate of exempt binaries ride on another's tests. A
    binary may opt out with `test = false` only while its crate keeps a tested target: an
    opted-out binary prints no header at all, so test_gate checks that against cargo metadata.
    The summary counts every SKIPPED line a test printed."""
    # (name, is cargo's own Doc-tests header, results): the flag records which branch matched,
    # because a [[test]] at path "Doc-tests x.rs" prints "Running Doc-tests x.rs (...)"
    binaries: list[tuple[str, bool, list[re.Match[str]]]] = []
    skipped = 0
    for line in output.splitlines():
        if header := _TEST_HEADER.match(line):
            doctests = header["doctests"] is not None
            binaries.append((header["binary"] or header["doctests"], doctests, []))
        elif result := _TEST_RESULT.search(line):
            if not binaries:
                return Verdict(False, f"unparseable: no cargo header above {line.strip()!r}")
            binaries[-1][2].append(result)  # doc-tests can print two (merged + standalone)
        elif _SKIPPED.match(line):
            skipped += 1
    results = [m for *_, found in binaries for m in found]
    if not results:
        return Verdict(False, f"no 'test result:' line (exit {returncode})")
    passed = sum(int(m["passed"]) for m in results)
    failed = sum(int(m["failed"]) for m in results)
    summary = f"{len(results)} test result lines: {passed} passed; {failed} failed"
    if skipped:
        summary += f"; {skipped} skipped"
    if any(m["status"] != "ok" for m in results) or failed:
        return Verdict(False, summary)
    for name, doctests, found in binaries:
        if not found:
            return Verdict(False, f"{summary} (no 'test result:' line for {name})")
        if sum(int(m["passed"]) for m in found) < 1 and not doctests:
            return Verdict(False, f"{summary} (zero tests ran in {name})")
    if passed < 1:
        return Verdict(False, f"{summary} (zero tests ran)")
    if returncode != 0:
        return Verdict(False, f"exit {returncode} despite: {summary}")
    return Verdict(True, summary)


_FAILURE_HEADER = re.compile(r"^---- .+ ----$")  # libtest's "---- <test> stdout ----"


def cargo_test_evidence(output: str) -> dict[str, list[Any]]:
    """What the record keeps of a cargo-test run besides its tail, each under the binary that
    printed it, exe and all (engine's and engine-harness's lib tests both run as "unittests
    src\\lib.rs"): every 'test result:' line, every SKIPPED line, and every failing test's whole
    section of output, from its '---- <test> stdout ----' header to the next 'failures:' line, so
    a failure early in a --no-fail-fast run reads in full after it has left the tail."""
    binary, section = "(no header)", None
    evidence: dict[str, list[Any]] = {"results": [], "failures": [], "skipped": []}
    for line in output.splitlines():
        header, failure = _TEST_HEADER.match(line), _FAILURE_HEADER.match(line.strip())
        ends = header or failure or line.strip() == "failures:" or _TEST_RESULT.search(line)
        if section is not None and not ends:
            section.append(line)
        elif header:
            section, binary = None, header["binary"] or header["doctests"]
        elif failure:
            section = [f"{binary}: {line.strip()}"]
            evidence["failures"].append(section)
        else:
            section = None
            if _TEST_RESULT.search(line):
                evidence["results"].append(f"{binary}: {line.strip()}")
            elif _SKIPPED.match(line):
                evidence["skipped"].append(f"{binary}: {line.strip()}")
    for lines in evidence["failures"]:  # without the blank lines around each section's output
        while len(lines) > 1 and not lines[-1].strip():
            lines.pop()
        while len(lines) > 1 and not lines[1].strip():
            del lines[1]
    return evidence


def judge_ruff_check(returncode: int, output: str) -> Verdict:
    found = re.search(r"^Found \d+ errors?.*$", output, re.MULTILINE)
    if found:
        return Verdict(False, found.group(0).strip())
    if returncode != 0:
        return Verdict(False, f"exit {returncode}: {_last_line(output)}")
    if "All checks passed!" not in output:
        return Verdict(False, f"no 'All checks passed!' line: {_last_line(output)}")
    return Verdict(True, "All checks passed!")


def judge_ruff_format(returncode: int, output: str) -> Verdict:
    marker = re.search(r"^.*(Would reformat|would be reformatted).*$", output, re.MULTILINE)
    if marker:
        return Verdict(False, marker.group(0).strip())
    if returncode != 0:
        return Verdict(False, f"exit {returncode}: {_last_line(output)}")
    ok = re.search(r"^\d+ files? already formatted$", output, re.MULTILINE)
    if not ok:
        return Verdict(False, f"no 'already formatted' line: {_last_line(output)}")
    return Verdict(True, ok.group(0))


_PYRIGHT_SUMMARY = re.compile(r"^(?P<errors>\d+) errors?, \d+ warnings?, \d+ informations?", re.M)


def judge_pyright(returncode: int, output: str) -> Verdict:
    summaries = list(_PYRIGHT_SUMMARY.finditer(output))
    if not summaries:
        return Verdict(False, f"no pyright summary line (exit {returncode}): {_last_line(output)}")
    line = output[summaries[-1].start() :].splitlines()[0].strip()
    if int(summaries[-1]["errors"]) != 0:
        return Verdict(False, line)
    if returncode != 0:
        return Verdict(False, f"exit {returncode} despite: {line}")
    return Verdict(True, line)


def judge_pytest(returncode: int, junit_xml: str | None, dirs: Sequence[str] = ()) -> Verdict:
    """Judge pytest from the JUnit XML it wrote, never from its console output. Each of `dirs`
    (repo-relative) must contribute >=1 test that ran, so one package's tests cannot hide
    another's that silently vanished."""
    if junit_xml is None:
        return Verdict(False, f"JUnit XML missing (exit {returncode})")
    try:
        root = ET.fromstring(junit_xml)
    except ET.ParseError as exc:
        return Verdict(False, f"JUnit XML unparseable: {exc}")
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    if not suites:
        return Verdict(False, f"JUnit XML has no <testsuite> (root <{root.tag}>)")
    try:
        counts = {
            key: sum(int(s.get(key, "0")) for s in suites)
            for key in ("tests", "failures", "errors", "skipped")
        }
    except ValueError as exc:
        return Verdict(False, f"JUnit XML has non-integer counts: {exc}")
    summary = (
        f"junit: tests={counts['tests']} failures={counts['failures']} "
        f"errors={counts['errors']} skipped={counts['skipped']}"
    )
    if counts["failures"] or counts["errors"]:
        return Verdict(False, summary)
    if counts["tests"] - counts["skipped"] < 1:
        return Verdict(False, f"{summary} (zero tests ran)")
    ran = [c.get("classname", "") for c in root.iter("testcase") if c.find("skipped") is None]
    for d in dirs:
        # pytest's classname is the test file's path, dotted: python/a/test_x.py -> python.a.test_x
        dotted = d.strip("/").removesuffix(".py").replace("/", ".")
        if not any(name == dotted or name.startswith(dotted + ".") for name in ran):
            return Verdict(False, f"{summary} (zero tests ran from {d})")
    if returncode != 0:
        return Verdict(False, f"exit {returncode} despite: {summary}")
    return Verdict(True, summary)


def pytest_dirs(pyproject: Path) -> list[str]:
    """The dirs that must each contribute a test, read from the root pyproject at gate time:
    every pytest testpath, then every uv workspace member (a glob match with a pyproject.toml),
    so a package under a shared testpath like python/ cannot hide behind its siblings."""
    tool = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("tool", {})
    cfg = tool.get("pytest", {})  # pytest 9 reads native [tool.pytest] as well as ini_options
    dirs = list(cfg.get("testpaths") or cfg.get("ini_options", {}).get("testpaths", []))
    for pattern in tool.get("uv", {}).get("workspace", {}).get("members", []):
        dirs += sorted(
            p.relative_to(pyproject.parent).as_posix()
            for p in pyproject.parent.glob(pattern)
            if (p / "pyproject.toml").is_file()
        )
    return dirs


_SELF_TEST_SUMMARY = re.compile(r"^(?P<passed>\d+)/(?P<total>\d+) checks passed$", re.MULTILINE)
_SELF_TEST_FAIL = "FAIL  "  # how the Kaggle runner's self-test starts the line of a failed check


def self_test_evidence(output: str) -> dict[str, list[Any]]:
    """Every failed check's line: what the sections after it print can push it past the tail."""
    return {
        "failures": [ln.strip() for ln in output.splitlines() if ln.startswith(_SELF_TEST_FAIL)]
    }


def judge_self_test(returncode: int, output: str) -> Verdict:
    """The Kaggle runner's self-test, from its closing 'N/M checks passed' line and exit code. It
    prints that line after its last section, so a crash at import or in a section leaves none and
    judges RED, and so does 0/0, since it exits 0 when no check ran at all."""
    fails = self_test_evidence(output)["failures"]
    first = f"; first: {fails[0]}" if fails else ""
    summaries = list(_SELF_TEST_SUMMARY.finditer(output))
    if not summaries:
        reason = f"no 'N/M checks passed' line (exit {returncode}): {_last_line(output)}"
        return Verdict(False, reason + first)
    line = summaries[-1].group(0)
    passed, total = int(summaries[-1]["passed"]), int(summaries[-1]["total"])
    if total < 1:
        return Verdict(False, f"{line} (zero checks ran)")
    if passed != total:
        return Verdict(False, line + first)
    if returncode != 0:
        return Verdict(False, f"exit {returncode} despite: {line}")
    return Verdict(True, line)


# ---------------------------------------------------------------- legs and runner


@dataclass(frozen=True)
class Leg:
    name: str
    argv: list[str]
    judge: Callable[[int, str], Verdict]
    evidence: Callable[[str], dict[str, list[Any]]] | None = None  # kept beside the tail
    # Seconds until it counts as hung: a real leg's sits well above its slowest under load, which
    # test_gate's SLOWEST holds, because a false RED costs a rerun of the gate and a real hang
    # costs only the wait
    limit: float = 3600.0
    env: Mapping[str, str] = field(default_factory=dict)


def _judge_pytest_from_disk(returncode: int, _output: str) -> Verdict:
    text = JUNIT.read_text(encoding="utf-8") if JUNIT.is_file() else None
    return judge_pytest(returncode, text, pytest_dirs(ROOT / "pyproject.toml"))


STORE_BIN = ROOT / "target" / "debug" / ("store.exe" if sys.platform == "win32" else "store")

LEGS: list[Leg] = [
    Leg("cargo-fmt", ["cargo", "fmt", "--all", "--check"], judge_cargo_fmt, limit=600.0),
    Leg(
        "cargo-clippy",
        ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
        judge_clippy,
        limit=3600.0,
    ),
    # --no-fail-fast: one failing binary must not hide whether the ones after it pass
    Leg(
        "cargo-test",
        ["cargo", "test", "--workspace", "--no-fail-fast"],
        judge_cargo_test,
        cargo_test_evidence,
        limit=3600.0,
    ),
    Leg("ruff-check", ["ruff", "check"], judge_ruff_check, limit=600.0),
    Leg("ruff-format", ["ruff", "format", "--check"], judge_ruff_format, limit=600.0),
    Leg("pyright", ["pyright"], judge_pyright, limit=1800.0),
    # -c pins the config pytest_dirs reads: a pytest.toml or pytest.ini would otherwise
    # outrank pyproject.toml, and pytest would collect from dirs the floor never checks
    Leg(
        "pytest",
        ["pytest", "-c", "pyproject.toml", f"--junitxml={JUNIT}", "-q"],
        _judge_pytest_from_disk,
        limit=14400.0,
        env={"TP_STORE_BIN": str(STORE_BIN)},
    ),
    # sys.executable, not "python": Windows looks beside the running interpreter before PATH, and
    # a venv's python.exe runs the base install's, which has no tipping_point
    Leg(
        "self-test",
        [sys.executable, "notebooks/kaggle_ising_runs.py", "--self-test"],
        judge_self_test,
        self_test_evidence,
        limit=3600.0,
    ),
]


TAIL_LINES = 200  # of each leg's output, kept in the record so a red leg reads without a re-run
KILL_WAIT = 30.0  # seconds a killed leg gets to be gone before the gate goes on without it
# What a leg starts (rustc, test binaries, the engine processes tests spawn) inherits its class.
# Normal is named, not 0: with no class given, a BelowNormal process's child is BelowNormal too
PRIORITIES = (
    {
        "belownormal": subprocess.BELOW_NORMAL_PRIORITY_CLASS,
        "normal": subprocess.NORMAL_PRIORITY_CLASS,
    }
    if sys.platform == "win32"
    else {"belownormal": 0, "normal": 0}
)
DEFAULT_PRIORITY = "belownormal"


def leg_env(environ: Mapping[str, str], cores: int | None) -> dict[str, str]:
    """The legs' environment: cargo builds on half the logical cores unless CARGO_BUILD_JOBS is
    already set."""
    return {"CARGO_BUILD_JOBS": str(max(1, (cores or 2) // 2)), **environ}


def machine(interval: float = 1.0) -> dict[str, object]:
    """Logical cores and how busy they were as the gate started, so a leg that went red under
    load says so: on Windows the share of all cores' time not idle over `interval` seconds,
    elsewhere the 1-minute load average."""
    cores = os.cpu_count()
    if sys.platform != "win32":
        return {"cores": cores, "load_average_1m": os.getloadavg()[0]}
    import ctypes
    from ctypes import wintypes

    def busy_and_total() -> tuple[int, int]:
        idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(t) for t in (idle, kernel, user)))
        idle_t, kernel_t, user_t = (
            (t.dwHighDateTime << 32) | t.dwLowDateTime for t in (idle, kernel, user)
        )
        return kernel_t + user_t - idle_t, kernel_t + user_t  # kernel time includes idle time

    busy0, total0 = busy_and_total()
    time.sleep(interval)
    busy1, total1 = busy_and_total()
    busy = round(100 * (busy1 - busy0) / max(1, total1 - total0), 1)
    return {"cores": cores, "cpu_busy_percent": busy}


def sweep_strays(when: str) -> list[dict[str, object]] | str | None:
    """Kill the strays and print what was found: the record's rows, None where processes cannot
    be listed, or why the sweep failed, which never stops the gate."""
    try:
        rows = strays.sweep(ROOT)
    except Exception as exc:  # housekeeping: the legs run whatever happens here
        print(f"strays at {when}: sweep failed: {exc!r}", flush=True)
        return f"sweep failed: {exc!r}"
    for line in strays.describe(rows):
        print(f"strays at {when}: {line}", flush=True)
    return rows


@dataclass(frozen=True)
class LegResult:
    leg: str
    returncode: int | None
    duration: float
    verdict: str
    verdict_source: str
    output_tail: list[str]
    evidence: dict[str, list[Any]]


class LegHung(Exception):
    """A leg killed at its limit: what it had printed, and how the kill went."""

    def __init__(self, output: str, killed: str) -> None:
        super().__init__(killed)
        self.output, self.killed = output, killed


def _kill_tree(proc: subprocess.Popen[Any]) -> str:
    """Kill a leg and every process it started, and say how that went: a kill that fails is the
    record's to tell, never a dead gate. shortcut: taskkill walks live parents, so a process whose
    parent has already exited survives (the strays sweep takes the engine's, and nothing it holds
    can block the gate); use a job object once such a survivor costs a run."""
    try:
        if sys.platform == "win32":
            said = strays.kill_tree(proc.pid)
        else:
            os.killpg(proc.pid, signal.SIGKILL)  # the leg leads its own session
            said = "killed its process group"
    except Exception as exc:
        said = f"could not kill its tree, so only the leg: {exc!r}"
        with contextlib.suppress(OSError):
            proc.kill()
    try:
        proc.wait(KILL_WAIT)
    except subprocess.TimeoutExpired:
        said += f"; still running {KILL_WAIT:g}s later"
    return said


def _run(leg: Leg, priority: str) -> tuple[int, str]:
    """A leg's exit code and everything it printed, or LegHung once it has been killed at its
    limit. The output goes to a file, not a pipe: whatever inherits it can hold a pipe open long
    after the leg is gone, and reading one to its end, on Windows in one blocking read, would wait
    for that process and lose the output so far if it never ended."""
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(
            leg.argv,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,  # one stream in write order: cargo's headers go to stderr
            env=leg_env({**leg.env, **os.environ}, os.cpu_count()),
            creationflags=PRIORITIES[priority],
            start_new_session=True,  # the process group _kill_tree kills where there is no taskkill
        )
        try:
            returncode = proc.wait(timeout=leg.limit)
        except subprocess.TimeoutExpired:
            killed = _kill_tree(proc)
            log.seek(0)
            raise LegHung(log.read(), killed) from None
        except BaseException:  # an interrupted gate leaves no leg behind
            _kill_tree(proc)
            raise
        log.seek(0)
        return returncode, log.read()


def run_leg(leg: Leg, priority: str = DEFAULT_PRIORITY) -> LegResult:
    start = time.perf_counter()
    output = ""
    try:
        if leg.name == "pytest":
            JUNIT.unlink(missing_ok=True)  # a stale report must never vouch for this run
        returncode, output = _run(leg, priority)
    except LegHung as hung:
        verdict, returncode, output = judge_hung(leg.limit, hung.killed), None, hung.output
    except FileNotFoundError:
        verdict, returncode = judge_missing_tool(leg.argv[0]), None
    except OSError as exc:  # also a stale JUnit report that cannot be deleted (held open)
        verdict, returncode = Verdict(False, f"tool could not start: {exc}"), None
    else:
        try:
            verdict = leg.judge(returncode, output)
        except Exception as exc:  # a crashing judge is a RED leg, never a dead gate
            verdict = Verdict(False, f"judge crashed: {exc!r}")
    return LegResult(
        leg=leg.name,
        returncode=returncode,
        duration=round(time.perf_counter() - start, 2),
        verdict="GREEN" if verdict.green else "RED",
        verdict_source=verdict.source,
        output_tail=output.splitlines()[-TAIL_LINES:],
        evidence=leg.evidence(output) if leg.evidence else {},
    )


def main(argv: list[str] | None = None) -> int:
    names = [leg.name for leg in LEGS]
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--leg", action="append", choices=names, help="run only this leg")
    args = parser.parse_args(argv)
    selected = [leg for leg in LEGS if not args.leg or leg.name in args.leg]
    priority = os.environ.get("TP_GATE_PRIORITY", DEFAULT_PRIORITY)
    if priority not in PRIORITIES:
        parser.error(f"TP_GATE_PRIORITY must be one of {list(PRIORITIES)}, not {priority!r}")

    OUT.mkdir(parents=True, exist_ok=True)
    swept = {"start": sweep_strays("start")}  # before the load sample: a stray's CPU is not load
    load = machine()
    said = ", ".join(f"{k} {v}" for k, v in load.items())
    print(f"machine at start: {said}, priority {priority}", flush=True)
    results = []
    for leg in selected:
        result = run_leg(leg, priority)
        results.append(result)
        print(
            f"{result.leg:<13} {result.verdict:<5} {result.duration:>7.2f}s  "
            f"{result.verdict_source}",
            flush=True,
        )
    swept["end"] = sweep_strays("end")

    record = OUT / f"gate-{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    legs = [asdict(r) for r in results]
    record.write_text(
        json.dumps(
            {"machine": load, "priority": priority, "strays": swept, "legs": legs}, indent=2
        ),
        encoding="utf-8",
    )
    red = [r.leg for r in results if r.verdict != "GREEN"]
    skips = [(r.leg, len(r.evidence["skipped"])) for r in results if r.evidence.get("skipped")]
    if red:  # each skip named by its leg, so it never reads as a red leg's
        named = "; skipped: " + ", ".join(f"{leg} {n}" for leg, n in skips) if skips else ""
        verdict = f"RED: {', '.join(red)}{named}"
    else:  # a green gate that skipped says so
        verdict = f"GREEN ({sum(n for _, n in skips)} skipped)" if skips else "GREEN"
    print(f"gate {verdict}  (record: {record})")
    return 1 if red else 0


if __name__ == "__main__":
    sys.exit(main())
