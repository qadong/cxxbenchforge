"""Data models for shared corpus, case results, and differential verdict."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

# ---------------------------------------------------------------------------
# Container-internal paths (fixed protocol; agent must honor these)
# ---------------------------------------------------------------------------

# Relative to container_repo inside the container.
BRATA_CORPUS_REL = "brata_corpus/corpus.jsonl"
BRATA_RESULTS_REL = "brata_results/case_results.jsonl"

# Mount points inside the container.
BRATA_PATCHES_MOUNT = "/brata_patches"
BRATA_INPUT_MOUNT = "/brata_input"  # host corpus dir mounted ro for candidate track
# Host work_dir bind mount (track_runner) so ``docker run --rm`` can still export artifacts.
BRATA_WORK_MOUNT = "/brata_work"


# ---------------------------------------------------------------------------
# OracleSpec
# ---------------------------------------------------------------------------

OracleCompare = Literal["exact", "numeric_tolerance", "exception_type_match", "status_only", "serialize_eq"]


@dataclass
class OracleSpec:
    compare: OracleCompare = "status_only"
    abs_tol: float | None = None
    rel_tol: float | None = None
    fields: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "OracleSpec":
        return cls(
            compare=d.get("compare", "status_only"),
            abs_tol=d.get("abs_tol"),
            rel_tol=d.get("rel_tol"),
            fields=list(d.get("fields") or []),
        )

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None and v != []}


# ---------------------------------------------------------------------------
# CorpusCase
# ---------------------------------------------------------------------------

@dataclass
class CorpusCase:
    case_id: str
    source_strategy: str
    input_payload: dict[str, Any]
    oracle_spec: OracleSpec = field(default_factory=OracleSpec)
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CorpusCase":
        return cls(
            case_id=d["case_id"],
            source_strategy=d.get("source_strategy", "unknown"),
            input_payload=d.get("input_payload") or {},
            oracle_spec=OracleSpec.from_dict(d.get("oracle_spec") or {}),
            meta=d.get("meta") or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "source_strategy": self.source_strategy,
            "input_payload": self.input_payload,
            "oracle_spec": self.oracle_spec.to_dict(),
            "meta": self.meta,
        }


# ---------------------------------------------------------------------------
# CaseResult
# ---------------------------------------------------------------------------

CaseStatus = Literal["pass", "fail", "error", "missing"]


@dataclass
class CaseResult:
    case_id: str
    ok: bool = False
    exit_code: int = -1
    exception_type: str | None = None
    exception_msg: str | None = None
    numeric_outputs: dict[str, float] = field(default_factory=dict)
    serialized_outputs: dict[str, str] = field(default_factory=dict)
    status: CaseStatus = "error"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CaseResult":
        def _to_dict_safe(v: Any) -> dict:
            """Agent may write numeric_outputs/serialized_outputs as non-dict; tolerate it."""
            if isinstance(v, dict):
                return v
            return {}

        return cls(
            case_id=d["case_id"],
            ok=bool(d.get("ok", False)),
            exit_code=int(d.get("exit_code", -1)),
            exception_type=d.get("exception_type"),
            exception_msg=d.get("exception_msg"),
            numeric_outputs=_to_dict_safe(d.get("numeric_outputs")),
            serialized_outputs=_to_dict_safe(d.get("serialized_outputs")),
            status=d.get("status", "error"),
        )

    @classmethod
    def missing(cls, case_id: str) -> "CaseResult":
        return cls(case_id=case_id, status="missing")

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "ok": self.ok,
            "exit_code": self.exit_code,
            "exception_type": self.exception_type,
            "exception_msg": self.exception_msg,
            "numeric_outputs": self.numeric_outputs,
            "serialized_outputs": self.serialized_outputs,
            "status": self.status,
        }


# ---------------------------------------------------------------------------
# CaseDiff
# ---------------------------------------------------------------------------

@dataclass
class CaseDiff:
    case_id: str
    match: bool
    golden: dict[str, Any]
    candidate: dict[str, Any]
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "match": self.match,
            "golden": self.golden,
            "candidate": self.candidate,
            "reason": self.reason,
        }


# ---------------------------------------------------------------------------
# DifferentialVerdict
# ---------------------------------------------------------------------------

DiffVerdictStatus = Literal["pass", "fail", "vacuous", "error", "skipped"]


@dataclass
class DifferentialVerdict:
    verdict: DiffVerdictStatus = "error"
    n_total: int = 0
    n_match: int = 0
    n_mismatch: int = 0
    n_missing: int = 0
    mismatch_cases: list[CaseDiff] = field(default_factory=list)
    missing_cases: list[str] = field(default_factory=list)
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "n_total": self.n_total,
            "n_match": self.n_match,
            "n_mismatch": self.n_mismatch,
            "n_missing": self.n_missing,
            "mismatch_cases": [c.to_dict() for c in self.mismatch_cases],
            "missing_cases": self.missing_cases,
            "reason": self.reason,
        }


# ---------------------------------------------------------------------------
# Corpus I/O helpers
# ---------------------------------------------------------------------------

def load_corpus(path: Path) -> list[CorpusCase]:
    """Load corpus.jsonl; tolerates partial files (skips invalid lines)."""
    cases: list[CorpusCase] = []
    if not path.exists():
        return cases
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if not isinstance(d, dict):
                    # e.g. harness emitted a bare number or JSON array element per line
                    continue
                cases.append(CorpusCase.from_dict(d))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return cases


def save_corpus(cases: list[CorpusCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")


def load_case_results(path: Path) -> list[CaseResult]:
    """Load case_results.jsonl; tolerates partial files (skips invalid lines)."""
    results: list[CaseResult] = []
    if not path.exists():
        return results
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if not isinstance(d, dict):
                    continue
                results.append(CaseResult.from_dict(d))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return results


def validate_case_results_file(path: Path) -> tuple[bool, str, int, int]:
    """Return (ok, reason, valid_count, invalid_count) for case_results.jsonl."""
    if not path.exists():
        return False, "case_results.jsonl missing", 0, 0
    if path.stat().st_size == 0:
        return False, "case_results.jsonl empty", 0, 0

    valid = 0
    invalid = 0
    first_error = ""
    with open(path, encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                d = json.loads(text)
                if not isinstance(d, dict):
                    raise TypeError("line is not a JSON object")
                CaseResult.from_dict(d)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                invalid += 1
                if not first_error:
                    first_error = f"line {lineno}: {exc}"
                continue
            valid += 1

    if valid == 0:
        return False, f"case_results.jsonl has no valid CaseResult JSON objects; first_error={first_error}", valid, invalid
    return True, "", valid, invalid
