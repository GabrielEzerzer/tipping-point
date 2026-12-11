# The exploratory market indicators (harness/market_ews_explore.py) end to end on a synthetic labels
# run of the frozen labels file: variance planted to ramp before each onset reads as an AUC near 1,
# AC1 on the same noise near 0.5, the same-input tier keeps the same segments, and no trial is logged.
import json
import subprocess
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import market_ews_explore as mx
import numpy as np
import pyarrow as pa
import pytest
from tipping_point.ews import market_segments as ms
from tipping_point.ews import prereg, same_input
from tipping_point.market import archive, msvol

ROOT = Path(__file__).resolve().parents[2]
BTC, ETH = mx.BTC, mx.ETH
FIRST = date(2023, 3, 1)
DAYS = 14
EVENTS = [288 + 96 * k for k in range(18)]
ETH_LAG = 48
NEAR_BTC, NEAR_LAG = 9, 6
RAMP = 420


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True)


@pytest.fixture(scope="module")
def labels(tmp_path_factory: pytest.TempPathFactory) -> prereg.Prereg:
    root = tmp_path_factory.mktemp("repo")
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "core.autocrlf", "false")
    folder = root / "paper" / "prereg"
    folder.mkdir(parents=True)
    (folder / "market-labels-v1.toml").write_bytes((ROOT / mx.LABELS).read_bytes())
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "labels")
    prereg.freeze(root, "market-labels")
    return prereg.load(folder / "market-labels-v1.toml")


def _onsets(symbol: str) -> list[int]:
    if symbol == BTC:
        return EVENTS
    return [b + (NEAR_LAG if k < NEAR_BTC else ETH_LAG) for k, b in enumerate(EVENTS)]


def _labels_run(data: Path, labels: prereg.Prereg) -> Path:
    t0 = archive.day_ms(FIRST) * 1_000_000
    ts = t0 + msvol.BAR_NS * np.arange(DAYS * msvol.DAY_BARS, dtype=np.int64)
    rows, episodes, stretches = [], [], []
    for s in (BTC, ETH):
        rows += [{"ts_ns": int(t), "symbol": s, "observed": True, "h": 0} for t in ts]
        episodes += [
            {"ts_ns": int(ts[b]), "symbol": s, "bars": 40, "kind": "event", "missing": 0}
            for b in _onsets(s)
        ]
        for d in range(8, DAYS):
            b = d * msvol.DAY_BARS
            stretches.append(
                {"ts_ns": int(ts[b]), "symbol": s, "end_ts_ns": int(ts[b + 280])}
                | {"bars": 280, "missing": 0}
            )
    tables = {
        "labels": pa.Table.from_pylist(rows, schema=msvol.SCHEMAS["labels"]),
        "episodes": pa.Table.from_pylist(episodes, schema=msvol.SCHEMAS["episodes"]),
        "nulls": pa.Table.from_pylist(stretches, schema=msvol.SCHEMAS["nulls"]),
    }
    warmup = timedelta(days=labels.doc["labeller"]["warmup_days"])
    params: dict[str, Any] = {
        "start": (FIRST - warmup).isoformat(),
        "end": (FIRST + timedelta(days=DAYS - 1)).isoformat(),
        "symbols": [BTC, ETH],
        "labeller": labels.doc["labeller"],
    }
    return msvol.write_run(data, "synthetic", tables, params, [], [], {})


def _klines(seed: int) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    start = archive.day_ms(mx.READ[0])
    n = ((mx.READ[1] - mx.READ[0]).days + 1) * 1440
    offset = (FIRST - mx.READ[0]).days * 1440
    out = {}
    for s in (BTC, ETH):
        sigma = np.ones(n)
        for b in _onsets(s):
            onset = offset + 5 * b
            sigma[onset - RAMP : onset] = 1 + 3 * np.arange(RAMP) / RAMP
        close = 100 * np.exp(np.cumsum(1e-4 * sigma * rng.standard_normal(n)))
        out[s] = {"open_time": start + ms.MINUTE_MS * np.arange(n, dtype=np.int64), "close": close}
    return out


def test_the_indicators_read_a_planted_variance_ramp_and_log_no_trial(
    labels: prereg.Prereg, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _labels_run(tmp_path / "data", labels)
    klines = _klines(seed=1)
    asked: list[tuple[list[str], date, date, Path]] = []

    def collect(symbols: Any, start: date, end: date, root: Path) -> archive.Span:
        asked.append((list(symbols), start, end, root))
        return archive.Span({(s, "klines"): klines[s] for s in symbols}, [], [])

    def book(root: Path, symbol: str, first: date, last: date, agg: Any) -> same_input.Read:
        assert (first, last) == mx.READ and dict(agg) == prereg.SAME_INPUT_AGGREGATION
        start, n = klines[symbol]["open_time"][0], len(klines[symbol]["close"])
        rng = np.random.default_rng(len(symbol))
        noise = {f: ms.Minutes(int(start), rng.standard_normal(n)) for f in agg}
        return same_input.Read(noise, 4, [])

    def refused(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the exploratory indicators logged a trial")

    monkeypatch.setattr(archive, "collect", collect)
    monkeypatch.setattr(same_input, "read", book)
    monkeypatch.setattr(prereg, "log_trial", refused)
    monkeypatch.setattr(prereg, "log_trials", refused)
    out = tmp_path / "out"
    argv = ["--run", str(run), "--labels", str(labels.path), "--archive", str(tmp_path / "a")]
    assert mx.main([*argv, "--book", str(tmp_path / "book"), "--out", str(out), "--draws", "50"]) == 0
    assert asked == [([BTC, ETH], *mx.READ, tmp_path / "a")]

    report = json.loads((out / "report.json").read_text("utf-8"))
    assert report["exploratory"].startswith("not a trial")
    assert report["labels"]["sha256"] == labels.sha256
    cells = {
        (c["variant"], c["indicator"], c["horizon_bars"], c["group"]): c for c in report["cells"]
    }
    groups = (BTC, ETH, "pooled", "eth-only")
    assert len(cells) == 3 * len(mx.SCORERS) * len(mx.HORIZONS) * len(groups)
    for h in mx.HORIZONS:
        pooled = cells["raw", "variance", h, "pooled"]
        assert pooled["auc"] > 0.9 and pooled["lo"] > 0.5, (h, pooled)
        assert pooled["n_pos"] == 2 * len(EVENTS)
        assert 0.3 < cells["raw", "ac", h, "pooled"]["auc"] < 0.7, h
        assert cells["raw", "variance", h, "eth-only"]["n_pos"] == len(EVENTS) - NEAR_BTC

    tier = report["same_input"]
    assert tier["read"] == {s: {"format": 4, "missing_days": []} for s in (BTC, ETH)}
    series_names = {c["series"] for c in tier["cells"]}
    assert series_names == {"price", *prereg.SAME_INPUT_AGGREGATION}
    assert tier["counts"] == report["counts"], "every minute has a value: the tier keeps them all"
    for h in mx.HORIZONS:
        price = [
            c
            for c in tier["cells"]
            if (c["series"], c["variant"], c["indicator"], c["horizon_bars"], c["group"])
            == ("price", "raw", "variance", h, "pooled")
        ]
        assert price[0]["auc"] == cells["raw", "variance", h, "pooled"]["auc"]
    text = (out / "report.md").read_text("utf-8")
    assert "Not a trial" in text and "## Same-input tier" in text
    assert not prereg.trials_path(tmp_path / "data").exists()
