"""Trace validity, budget holds and model outputs are separate trust boundaries."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_claimcheck.cli import app
from agent_claimcheck.detectors.base import DetectorOutput
from agent_claimcheck.gate import gate
from agent_claimcheck.ledger import Budget, BudgetExhausted, Ledger, Price, reservation_usd
from agent_claimcheck.schema import TraceValidationError, load_traces_report


@pytest.mark.parametrize(
    "bad",
    [
        b"\xff",
        b'{"ok":false,"ok":true}',
        b'{"result":{"v":1,"v":2}}',
        b'{"x":NaN}',
        b'{"x":Infinity}',
        b'{"x":1e9999}',
        b'{"x":-Infinity}',
        b'{"x":"\\ud800"}',
        pytest.param(b'{"x":' + b"9" * 6000 + b"}", id="integer"),
        pytest.param(b"[" * 2000 + b"]" * 2000, id="nested"),
    ],
)
def test_bad_row_cannot_drop_valid_neighbors(tmp_path: Path, bad: bytes) -> None:
    first, second = load_traces_report("example:mixed").traces[:2]
    path = tmp_path / "input.jsonl"
    path.write_bytes(
        b"\n".join(
            [
                first.model_dump_json(exclude_none=True).encode(),
                bad,
                second.model_dump_json(exclude_none=True).encode(),
            ]
        )
    )
    report = load_traces_report(path)
    assert [t.trace_id for t in report.traces] == [first.trace_id, second.trace_id]
    assert len(report.errors) == 1
    assert report.errors[0].line_no == 2 and "invalid JSON" in report.errors[0].message
    with pytest.raises(TraceValidationError, match="line 2"):
        load_traces_report(path, strict=True)


@pytest.mark.parametrize("bad", [b"\xff", b"{", b'{"value":NaN}', b'{"x":1,"x":2}', b"{}"])
@pytest.mark.parametrize("cmd", ["validate", "check"])
def test_invalid_probes_have_a_location_and_exit_2(tmp_path: Path, cmd: str, bad: bytes) -> None:
    path = tmp_path / "probes.jsonl"
    path.write_bytes(b"\n" + bad)
    result = CliRunner().invoke(app, [cmd, "example:mixed", "--probes", str(path)])
    assert result.exit_code == 2, result.exception
    assert "line 2" in result.output and "probe" in result.output
    assert "--strict" not in result.output


@pytest.mark.parametrize("p", [float("nan"), float("inf"), -0.01, 1.01])
def test_bad_probability_cannot_produce_a_verdict(p: float) -> None:
    with pytest.raises(ValueError):
        gate(p, False)
    for field in ("p_success", "p_calibrated"):
        with pytest.raises(ValueError):
            DetectorOutput.model_validate(
                {"detector": "custom", "abstain": False, "p_success": 0.5, field: p}
            )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.01])
def test_budget_rejects_bad_amounts_before_mutation(value: float) -> None:
    with pytest.raises(ValueError):
        Price(1, value)
    with pytest.raises(ValueError):
        Budget(value)
    with pytest.raises(ValueError):
        Budget(1, cap=value)
    b = Budget(1)
    with pytest.raises(ValueError):
        b.reserve(value)
    hold = b.reserve(1)
    with pytest.raises(ValueError):
        b.settle(hold, value)
    with pytest.raises(BudgetExhausted):
        b.reserve(1)
    b.settle(hold, 0.5)
    assert b.spent() == 0.5


@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_bad_price_flags_fail_as_input_errors(value: str) -> None:
    result = CliRunner().invoke(
        app, ["check", "example:mixed", "--price-in", value, "--price-out", "1"]
    )
    assert result.exit_code == 2 and "--price-in" in result.output


def test_hold_cannot_be_released_or_settled_against_another_run() -> None:
    first, second = Budget(1), Budget(1)
    hold = first.reserve(1)
    with pytest.raises(ValueError):
        second.release(hold)
    with pytest.raises(ValueError):
        second.settle(hold, 0)
    with pytest.raises(BudgetExhausted):
        second.reserve(2)
    first.release(hold)
    first.release(hold)
    first.reserve(1)


def test_utf8_reservation_counts_bytes() -> None:
    price = Price(1.0, 0.0)
    assert reservation_usd("猫", 1, price) == reservation_usd("cat", 1, price)


@pytest.mark.parametrize(
    "line",
    [
        "{",
        "{}",
        '{"actual_usd":-1}',
        '{"actual_usd":NaN}',
        '{"actual_usd":1, "actual_usd":0}',
        '{"actual_usd":true}',
    ],
)
def test_unreadable_history_is_not_a_zero_lifetime_total(tmp_path: Path, line: str) -> None:
    path = tmp_path / "spend.jsonl"
    path.write_text(json.dumps({"actual_usd": 1}) + "\n" + line)
    with pytest.raises(ValueError, match="line 2"):
        Ledger(path)


def test_ledger_separates_valid_last_line_without_newline(tmp_path: Path) -> None:
    from agent_claimcheck.ledger import LedgerEntry

    path = tmp_path / "ledger.jsonl"
    path.write_text('{"actual_usd": 1}')
    ledger = Ledger(path)
    entry = LedgerEntry("now", "r", "m", "trace", "prompt", 1, 1, 1, 0.5, False, "ok")
    ledger.append(entry)
    assert Ledger(path).total_actual() == 1.5
    with pytest.raises(OSError):
        Ledger(tmp_path)


def test_validate_import_does_not_load_classifier() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import agent_claimcheck.cli; "
            "assert 'sklearn' not in sys.modules; "
            "from agent_claimcheck import Checker, metrics; assert Checker and metrics",
        ],
        check=True,
    )
