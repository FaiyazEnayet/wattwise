"""Provenance quarantine for legacy and modeled outputs.

WattWise grew in layers: a seeded synthetic demo, modeled experiments
anchored to measured totals, and the validated current report built
from the original meter intervals and bill line items. All three are
kept, because the history is part of the record. What this module
adds is one explicit, read-only distinction so the layers can never
be confused:

- ``observed``: real observed history, and validated current reports
  built from it. Only observed output may support a household claim.
- ``scenario``: modeled experiments and counterfactuals (what-if
  scenarios, forecasts, optimizer schedules, tariff arithmetic, and
  the modeled appliance split inside the measured-anchor profile).
  Scenario output may support a scenario claim, stated as one, and
  never an observed household claim.
- ``demo``: synthetic demo data and legacy mock output. Demo output
  is historical by construction: it can never be marked current and
  never supports a household claim.

Every output also carries a status, ``current`` or ``historical``.
A mixed output takes the weakest label of its parts: the
measured-anchor metrics, for example, are ``scenario`` because their
appliance split and optimizer figures are modeled, even though the
period totals inside them are measured.

The gates here are the quarantine. ``attach_provenance`` labels a
payload without altering any number in it and records a fingerprint
of its numeric leaves, so a number replaced after labeling is
detected by ``validate_provenance``. ``mark_current`` refuses demo
output outright and refuses any output whose recorded input digest
does not match the current inputs, so a planted outdated output
cannot be re-marked as current. ``require_household_claim_source``
refuses scenario and demo output as a source for household claims.

The registry below classifies the shipped artifacts and entrypoints.
Unknown paths and entrypoints raise instead of silently defaulting:
a new generated output must be classified here before it ships.

Nothing here deletes or rewrites research history. Historical
outputs stay in place with their numbers untouched; they gain a
label that says what they are.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

PROVENANCE_SCHEMA = "wattwise-provenance/1"

KINDS = ("observed", "scenario", "demo")
STATUSES = ("current", "historical")


class ProvenanceError(ValueError):
    """An output's provenance is missing, invalid, or disallowed."""


@dataclass(frozen=True)
class Provenance:
    """Read-only provenance label for one generated output."""

    kind: str
    status: str
    source: str
    input_digest: str | None = None
    note: str | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ProvenanceError(
                f"unknown provenance kind {self.kind!r}; "
                f"expected one of {KINDS}")
        if self.status not in STATUSES:
            raise ProvenanceError(
                f"unknown provenance status {self.status!r}; "
                f"expected one of {STATUSES}")
        if self.kind == "demo" and self.status == "current":
            raise ProvenanceError(
                "demo output is synthetic and historical by "
                "construction; it can never be marked current")
        if not self.source:
            raise ProvenanceError("provenance requires a source")

    @property
    def household_claims_allowed(self) -> bool:
        """Only current observed output supports a household claim."""
        return self.kind == "observed" and self.status == "current"

    def to_dict(self) -> dict:
        block = {
            "schema": PROVENANCE_SCHEMA,
            "kind": self.kind,
            "status": self.status,
            "source": self.source,
            "household_claims_allowed": self.household_claims_allowed,
        }
        if self.input_digest is not None:
            block["input_digest"] = self.input_digest
        if self.note is not None:
            block["note"] = self.note
        return block


def provenance_block(kind: str, status: str, source: str,
                     input_digest: str | None = None,
                     note: str | None = None) -> dict:
    """Validated provenance dict for embedding in a generated output."""
    return Provenance(kind=kind, status=status, source=source,
                      input_digest=input_digest, note=note).to_dict()


def _numeric_leaves(value, path: str, leaves: list) -> None:
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            if path == "" and key == "provenance":
                continue
            _numeric_leaves(value[key], f"{path}/{key}", leaves)
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _numeric_leaves(item, f"{path}[{i}]", leaves)
    elif isinstance(value, bool) or value is None or isinstance(value, str):
        return
    elif isinstance(value, (int, float)):
        # Canonical 9-significant-digit rendering, matching the
        # frozen-report JSON convention, so a label survives a
        # canonical-JSON round trip while a replaced number does not.
        leaves.append([path, repr(float(f"{float(value):.9g}"))])
    else:
        # Non-JSON leaves (for example a forecast DataFrame) are
        # recorded by type only; their contents are outside the
        # fingerprint and the label says so by construction.
        leaves.append([path, f"<{type(value).__name__}>"])


def numeric_fingerprint(payload) -> str:
    """SHA-256 over every numeric leaf of a payload, by path.

    The top-level ``provenance`` block is excluded, so the
    fingerprint of a labeled payload equals the fingerprint of the
    same payload before labeling. Any number replaced, added, or
    removed after labeling changes the fingerprint.
    """
    leaves: list = []
    _numeric_leaves(payload, "", leaves)
    raw = json.dumps(leaves, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def attach_provenance(payload: dict, provenance: Provenance) -> dict:
    """Return a labeled copy of ``payload``; no number is altered.

    The original payload is left untouched. Labeling over an
    existing provenance block is refused rather than replaced, so a
    label can never be silently swapped for a stronger one.
    """
    if not isinstance(payload, dict):
        raise ProvenanceError("only dict payloads carry provenance")
    if "provenance" in payload:
        raise ProvenanceError(
            "payload already carries provenance; refusing to replace it")
    before = numeric_fingerprint(payload)
    labeled = copy.deepcopy(payload)
    block = provenance.to_dict()
    block["numeric_fingerprint"] = before
    labeled["provenance"] = block
    if numeric_fingerprint(labeled) != before:
        raise ProvenanceError("labeling altered a numerical value")
    return labeled


def validate_provenance(payload) -> dict:
    """Validate a payload's provenance block; return the block.

    Raises when the block is missing or malformed, when demo output
    claims to be current, or when a number was replaced after
    labeling (the recorded numeric fingerprint no longer matches).
    """
    if not isinstance(payload, dict) or "provenance" not in payload:
        raise ProvenanceError("output carries no provenance label")
    block = payload["provenance"]
    if not isinstance(block, dict) or block.get("schema") != PROVENANCE_SCHEMA:
        raise ProvenanceError("provenance block has an unknown schema")
    # Re-running the constructor re-checks kind, status, and the
    # demo-never-current rule on data that may have been hand-edited.
    Provenance(kind=block.get("kind"), status=block.get("status"),
               source=block.get("source"),
               input_digest=block.get("input_digest"),
               note=block.get("note"))
    recorded = block.get("numeric_fingerprint")
    if recorded is not None and recorded != numeric_fingerprint(payload):
        raise ProvenanceError(
            "a numerical value changed after labeling; the output no "
            "longer matches its provenance fingerprint")
    return block


def require_current(payload, expected_input_digest: str | None = None) -> dict:
    """Return the provenance block only if the output is current.

    Historical and demo output is refused. When an expected input
    digest is given, the output must record that exact digest: an
    outdated output built from superseded inputs is refused even if
    its label was edited to say current.
    """
    block = validate_provenance(payload)
    if block["status"] != "current":
        raise ProvenanceError(
            f"{block['kind']} output from {block['source']} is "
            f"{block['status']}, not current")
    if expected_input_digest is not None \
            and block.get("input_digest") != expected_input_digest:
        raise ProvenanceError(
            "output was built from different inputs than the current "
            "ones; it is outdated and cannot be treated as current")
    return block


def mark_current(payload, expected_input_digest: str) -> dict:
    """Return a copy marked current, or refuse.

    Demo output can never be marked current. Any other output must
    record an input digest matching ``expected_input_digest``: an
    outdated output, or one whose vintage is unknown, cannot be
    re-marked as current. Numbers are never altered.
    """
    block = validate_provenance(payload)
    if block["kind"] == "demo":
        raise ProvenanceError(
            "demo output can never be marked current")
    if not expected_input_digest \
            or block.get("input_digest") != expected_input_digest:
        raise ProvenanceError(
            "output does not record the current input digest; an "
            "outdated or undated output cannot be marked current")
    promoted = copy.deepcopy(payload)
    promoted["provenance"] = {
        **block,
        "status": "current",
        "household_claims_allowed": block["kind"] == "observed",
    }
    validate_provenance(promoted)
    return promoted


def require_household_claim_source(payload, current: bool = True) -> dict:
    """Return the block only if the output may source a household claim.

    Scenario and demo output are refused outright. With
    ``current=True`` (the default) the output must also be current;
    historical observed history may source a historical claim with
    ``current=False``.
    """
    block = validate_provenance(payload)
    if block["kind"] != "observed":
        raise ProvenanceError(
            f"{block['kind']} output from {block['source']} cannot be "
            "a source for household claims; only observed output can")
    if current and block["status"] != "current":
        raise ProvenanceError(
            "historical observed output cannot source a current "
            "household claim")
    return block


def audit_corpus(corpus: dict) -> dict:
    """Provenance coverage over a fixed generated report corpus."""
    unlabeled = []
    for name, payload in corpus.items():
        try:
            validate_provenance(payload)
        except ProvenanceError:
            unlabeled.append(name)
    total = len(corpus)
    labeled = total - len(unlabeled)
    return {
        "total": total,
        "labeled": labeled,
        "coverage": (labeled / total) if total else 0.0,
        "unlabeled": sorted(unlabeled),
    }


# ---------------------------------------------------------------------
# Registry: the single explicit classification of shipped artifacts
# and entrypoints. Mixed outputs take the weakest label of their
# parts. Adding a generated output means classifying it here first.
# ---------------------------------------------------------------------

def _entry(kind, status, source, note=None):
    return Provenance(kind=kind, status=status, source=source, note=note)


_PATH_REGISTRY = {
    # Validated current report and its dashboard.
    "demo/analysis.json": _entry(
        "observed", "current", "wattwise.decision_analysis.build_report",
        "Validated current report; its evidence manifest digest is "
        "the currency check (verify_reuse)."),
    "docs/dashboard.html": _entry(
        "observed", "current", "scripts.make_dashboard.main",
        "Renders demo/analysis.json; regenerated by the dashboard "
        "build, never hand-edited."),
    # Historical modeled experiments on observed data.
    "demo/forecast_tournament.json": _entry(
        "scenario", "historical", "scripts.run_forecast_tournament",
        "Forecast model tournament on observed history; a modeled "
        "experiment, retained as research history."),
    "demo/neural_forecast.json": _entry(
        "scenario", "historical", "scripts.run_neural_forecast",
        "Neural forecaster benchmark; not promoted."),
    "demo/weather_falsification.json": _entry(
        "scenario", "historical", "scripts.run_weather_falsification",
        "Weather association falsification study."),
    # Measured-anchor profile and metrics: measured totals, modeled
    # appliance split, so the weakest label applies.
    "demo/real_metrics.json": _entry(
        "scenario", "historical", "scripts.build_demo.build_measured",
        "Measured period totals with a modeled appliance split and "
        "optimizer figures; modeled fields are not observations."),
    "demo/real_profile.csv": _entry(
        "scenario", "historical",
        "wattwise.measured.make_measured_profile",
        "Hourly totals anchored to measured data; the appliance "
        "split within each hour is modeled."),
    # Synthetic demo artifacts.
    "demo/metrics.json": _entry(
        "demo", "historical", "scripts.build_demo.main",
        "Seeded synthetic demo metrics; never a household claim "
        "source."),
    "demo/profile.csv": _entry(
        "demo", "historical", "wattwise.profile.make_demo_profile"),
    "demo/end_use.csv": _entry(
        "demo", "historical", "wattwise.profile.make_demo_profile",
        "Synthetic per-appliance split of the demo profile."),
    "demo/weather.csv": _entry(
        "demo", "historical", "wattwise.profile.make_demo_weather"),
    "tests/fixtures/synthetic/example_report.json": _entry(
        "demo", "historical", "scripts.make_synthetic_fixture",
        "Invented households for public CI; no measured data."),
}

_ENTRYPOINT_REGISTRY = {
    # Canonical observed pipelines.
    "wattwise.decision_analysis.build_report": _entry(
        "observed", "current", "wattwise.decision_analysis.build_report"),
    "wattwise.household.build_household_report": _entry(
        "observed", "current",
        "wattwise.household.build_household_report",
        "Summarizes caller-supplied household files; the CLI "
        "records the operator-declared provenance, demo for "
        "synthetic files."),
    "scripts.make_dashboard.main": _entry(
        "observed", "current", "scripts.make_dashboard.main"),
    # Scenario generators: modeled experiments and counterfactuals.
    "wattwise.whatif.solar_scenario": _entry(
        "scenario", "current", "wattwise.whatif.solar_scenario"),
    "wattwise.whatif.ev_scenario": _entry(
        "scenario", "current", "wattwise.whatif.ev_scenario"),
    "wattwise.whatif.heat_pump_scenario": _entry(
        "scenario", "current", "wattwise.whatif.heat_pump_scenario"),
    "wattwise.optimize.optimize_load_shift": _entry(
        "scenario", "current", "wattwise.optimize.optimize_load_shift"),
    "wattwise.optimize.optimize_consecutive_cycles": _entry(
        "scenario", "current",
        "wattwise.optimize.optimize_consecutive_cycles"),
    "wattwise.optimize.optimize_month": _entry(
        "scenario", "current", "wattwise.optimize.optimize_month"),
    "wattwise.forecast.forecast_month_bill": _entry(
        "scenario", "current", "wattwise.forecast.forecast_month_bill"),
    "wattwise.insights.report": _entry(
        "scenario", "current", "wattwise.insights.report",
        "Decision-support sections computed from measured inputs; "
        "forecasts and what-ifs inside are scenarios."),
    "wattwise.measured.make_measured_profile": _entry(
        "scenario", "historical",
        "wattwise.measured.make_measured_profile",
        "Measured anchors with a modeled appliance split."),
    "scripts.build_demo.build_measured": _entry(
        "scenario", "historical", "scripts.build_demo.build_measured"),
    # Demo and legacy paths.
    "wattwise.profile.make_demo_profile": _entry(
        "demo", "historical", "wattwise.profile.make_demo_profile"),
    "wattwise.profile.make_demo_weather": _entry(
        "demo", "historical", "wattwise.profile.make_demo_weather"),
    "scripts.build_demo.main": _entry(
        "demo", "historical", "scripts.build_demo.main"),
    "scripts.make_dashboard.legacy_main": _entry(
        "demo", "historical", "scripts.make_dashboard.legacy_main",
        "Legacy demo dashboard; requires an explicit opt-in and is "
        "superseded by scripts.make_dashboard.main."),
}


def classify_path(path: str) -> Provenance:
    """Registry classification for a shipped artifact path."""
    try:
        return _PATH_REGISTRY[path]
    except KeyError:
        raise ProvenanceError(
            f"{path!r} is not classified in the provenance registry; "
            "classify it before shipping it as a generated output"
        ) from None


def classify_entrypoint(name: str) -> Provenance:
    """Registry classification for a generator entrypoint."""
    try:
        return _ENTRYPOINT_REGISTRY[name]
    except KeyError:
        raise ProvenanceError(
            f"{name!r} is not classified in the provenance registry; "
            "classify it before shipping it as a generated output"
        ) from None


def registered_paths() -> tuple:
    return tuple(sorted(_PATH_REGISTRY))


def registered_entrypoints() -> tuple:
    return tuple(sorted(_ENTRYPOINT_REGISTRY))


# ---------------------------------------------------------------------
# Canonical-pipeline import quarantine. The validated pipelines must
# never import modeled appliance splits (or the demo generators that
# produce them) as observations.
# ---------------------------------------------------------------------

CANONICAL_MODULES = (
    "decision_analysis",
    "contracts",
    "household",
    "tariff_sweep",
    "tariff_sensitivity",
    "greenbutton",
)

QUARANTINED_MODULES = frozenset({
    "profile", "measured", "whatif", "optimize", "forecast",
    "insights", "disagg", "analyze", "anomalies", "weather",
    "legacy",
})

QUARANTINED_NAMES = frozenset({
    "make_demo_profile", "make_demo_weather", "make_measured_profile",
    "appliance_breakdown", "disaggregate", "learn_shapes",
})


def canonical_import_violations(root) -> list:
    """Imports of quarantined modeled-split code by canonical modules.

    Scans ``src/wattwise/<canonical>.py`` under ``root`` and returns
    one string per violation; an empty list means the canonical
    pipelines are clean.
    """
    pkg = Path(root) / "src" / "wattwise"
    violations = []
    for module in CANONICAL_MODULES:
        path = pkg / f"{module}.py"
        if not path.exists():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"),
                         filename=str(path))
        for node in ast.walk(tree):
            imported = []
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                imported = [base] + [
                    f"{base}.{alias.name}" if base else alias.name
                    for alias in node.names]
                for alias in node.names:
                    if alias.name in QUARANTINED_NAMES:
                        violations.append(
                            f"{module}.py imports {alias.name} "
                            f"(modeled appliance split)")
            for name in imported:
                parts = name.split(".")
                if "wattwise" in parts:
                    tail = parts[parts.index("wattwise") + 1:]
                elif node.__class__ is ast.ImportFrom and node.level:
                    tail = parts
                else:
                    continue
                if tail and tail[0] in QUARANTINED_MODULES:
                    violations.append(
                        f"{module}.py imports wattwise.{tail[0]} "
                        f"(quarantined legacy or modeled path)")
    return sorted(set(violations))
