"""agent-claimcheck: check AI agent success claims against trace evidence."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from agent_claimcheck.rules.engine import RulePack, load_rule_pack
from agent_claimcheck.schema import load_traces

if TYPE_CHECKING:
    from agent_claimcheck import metrics
    from agent_claimcheck.checker import Checker, CheckResult
    from agent_claimcheck.detectors.base import Detector, DetectorOutput, register_detector


def __getattr__(name: str) -> Any:
    """Keep the CLI help and schema validation independent of classifier imports."""
    if name == "metrics":
        return import_module(".metrics", __name__)
    if name in {"Checker", "CheckResult"}:
        module = ".checker"
    elif name in {"Detector", "DetectorOutput", "register_detector"}:
        module = ".detectors.base"
    else:
        raise AttributeError(name)
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


__version__ = "0.1.2"

__all__ = [
    "CheckResult",
    "Checker",
    "Detector",
    "DetectorOutput",
    "RulePack",
    "__version__",
    "load_rule_pack",
    "load_traces",
    "metrics",
    "register_detector",
]
