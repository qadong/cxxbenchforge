"""Case-level oracle comparison and differential verdict aggregation."""
from __future__ import annotations

import math
from typing import Any

from .corpus_models import (
    CaseDiff,
    CaseResult,
    CorpusCase,
    DifferentialVerdict,
    OracleSpec,
)


# ---------------------------------------------------------------------------
# Single-case comparison
# ---------------------------------------------------------------------------

def _numeric_close(a: float, b: float, abs_tol: float, rel_tol: float) -> bool:
    """True iff a and b are within the given absolute or relative tolerance."""
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isinf(a) and math.isinf(b):
        return math.copysign(1.0, a) == math.copysign(1.0, b)
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def _compare_exact(golden: CaseResult, candidate: CaseResult) -> tuple[bool, str | None]:
    if golden.status != candidate.status:
        return False, f"status: {golden.status!r} vs {candidate.status!r}"
    if golden.ok != candidate.ok:
        return False, f"ok: {golden.ok} vs {candidate.ok}"
    if golden.serialized_outputs != candidate.serialized_outputs:
        return False, "serialized_outputs differ"
    if golden.numeric_outputs != candidate.numeric_outputs:
        return False, "numeric_outputs differ (exact)"
    return True, None


def _compare_numeric_tolerance(
    golden: CaseResult, candidate: CaseResult, oracle: OracleSpec
) -> tuple[bool, str | None]:
    abs_tol = oracle.abs_tol if oracle.abs_tol is not None else 1e-9
    rel_tol = oracle.rel_tol if oracle.rel_tol is not None else 1e-6

    if golden.ok != candidate.ok:
        return False, f"ok: {golden.ok} vs {candidate.ok}"
    if golden.exception_type != candidate.exception_type:
        return False, f"exception_type: {golden.exception_type!r} vs {candidate.exception_type!r}"

    g_num = golden.numeric_outputs or {}
    c_num = candidate.numeric_outputs or {}
    all_keys = set(g_num) | set(c_num)
    for key in sorted(all_keys):
        gv = g_num.get(key)
        cv = c_num.get(key)
        if gv is None or cv is None:
            return False, f"numeric_outputs[{key!r}] missing in one track"
        try:
            if not _numeric_close(float(gv), float(cv), abs_tol, rel_tol):
                return False, f"numeric_outputs[{key!r}]: {gv} vs {cv} (abs_tol={abs_tol}, rel_tol={rel_tol})"
        except (TypeError, ValueError):
            if gv != cv:
                return False, f"numeric_outputs[{key!r}] non-numeric mismatch: {gv!r} vs {cv!r}"
    return True, None


def _compare_exception_type_match(
    golden: CaseResult, candidate: CaseResult
) -> tuple[bool, str | None]:
    if golden.exception_type != candidate.exception_type:
        return False, f"exception_type: {golden.exception_type!r} vs {candidate.exception_type!r}"
    return True, None


def _compare_status_only(
    golden: CaseResult, candidate: CaseResult
) -> tuple[bool, str | None]:
    gok = "pass" if golden.ok else "fail"
    cok = "pass" if candidate.ok else "fail"
    if gok != cok:
        return False, f"ok: {golden.ok} vs {candidate.ok}"
    return True, None


def _compare_serialize_eq(
    golden: CaseResult, candidate: CaseResult, oracle: OracleSpec
) -> tuple[bool, str | None]:
    fields = oracle.fields or list(golden.serialized_outputs.keys())
    for key in fields:
        gv = golden.serialized_outputs.get(key)
        cv = candidate.serialized_outputs.get(key)
        if gv != cv:
            return False, f"serialized_outputs[{key!r}]: {str(gv)[:200]!r} vs {str(cv)[:200]!r}"
    return True, None


def compare_case_result(
    golden: CaseResult,
    candidate: CaseResult,
    oracle: OracleSpec,
) -> CaseDiff:
    """Compare a single case result pair according to oracle_spec. Returns CaseDiff."""
    if golden.status == "missing":
        return CaseDiff(case_id=golden.case_id, match=False,
                        golden=golden.to_dict(), candidate=candidate.to_dict(),
                        reason="missing in golden track")
    if candidate.status == "missing":
        return CaseDiff(case_id=golden.case_id, match=False,
                        golden=golden.to_dict(), candidate=candidate.to_dict(),
                        reason="missing in candidate track")

    compare = oracle.compare
    if compare == "exact":
        ok, reason = _compare_exact(golden, candidate)
    elif compare == "numeric_tolerance":
        ok, reason = _compare_numeric_tolerance(golden, candidate, oracle)
    elif compare == "exception_type_match":
        ok, reason = _compare_exception_type_match(golden, candidate)
    elif compare == "serialize_eq":
        ok, reason = _compare_serialize_eq(golden, candidate, oracle)
    else:
        ok, reason = _compare_status_only(golden, candidate)

    return CaseDiff(
        case_id=golden.case_id,
        match=ok,
        golden=golden.to_dict(),
        candidate=candidate.to_dict(),
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Vacuous match detection
# ---------------------------------------------------------------------------

def _is_infrastructure_failure(result: CaseResult) -> bool:
    """True if this case result looks like a patch-apply or environment failure, not a real test outcome."""
    if result.status == "missing":
        return True
    if result.exit_code in (2, 127, 124):
        return True
    if result.exception_type in ("SystemExit", "EnvironmentError"):
        return True
    return False


def _is_vacuous(
    golden_results: list[CaseResult],
    candidate_results: list[CaseResult],
) -> bool:
    """Returns True if all cases on both tracks are infrastructure failures (apply/env errors)."""
    if not golden_results or not candidate_results:
        return True
    c_by_id = {r.case_id: r for r in candidate_results}
    for g in golden_results:
        c = c_by_id.get(g.case_id)
        if c is None:
            continue
        if not (_is_infrastructure_failure(g) and _is_infrastructure_failure(c)):
            return False
    return True


# ---------------------------------------------------------------------------
# Corpus-level differential comparison
# ---------------------------------------------------------------------------

def differential_compare(
    golden_results: list[CaseResult],
    candidate_results: list[CaseResult],
    corpus: list[CorpusCase],
) -> DifferentialVerdict:
    """
    Align golden and candidate results by case_id, compare per oracle_spec, return DifferentialVerdict.

    Missing cases (ran on golden but not on candidate, or vice versa) count as mismatches.
    Vacuous: all cases failed with infrastructure errors on both tracks → verdict='vacuous'.

    If corpus is empty but results are present (e.g. corpus used non-JSONL format), fall back to
    aligning by golden_results case_ids with a default OracleSpec (status_only comparison).
    """
    # Build oracle_by_id from corpus (may be empty if corpus used non-JSONL format)
    oracle_by_id: dict[str, OracleSpec] = {c.case_id: c.oracle_spec for c in corpus}

    # Determine the set of case_ids to compare.
    # Priority:
    #   1. corpus order (if corpus case_ids overlap with golden_results)
    #   2. golden_results order (fallback when corpus is empty OR case_ids are disjoint)
    #
    # Disjoint case_ids happen when the harness writes corpus entries with "property name"
    # IDs but case_results entries with numeric/different IDs. Forcing corpus alignment
    # in that case would mark every case as "missing" — so we fall back to golden_results.
    golden_ids = {r.case_id for r in golden_results}
    corpus_ids_in_golden = [c.case_id for c in corpus if c.case_id in golden_ids]

    if corpus and corpus_ids_in_golden:
        case_ids = [c.case_id for c in corpus]
    elif golden_results:
        case_ids = [r.case_id for r in golden_results]
    else:
        return DifferentialVerdict(
            verdict="vacuous", reason="empty corpus: no cases generated"
        )

    if _is_vacuous(golden_results, candidate_results):
        return DifferentialVerdict(
            verdict="vacuous",
            n_total=len(case_ids),
            reason="all cases are infrastructure failures on both tracks (apply/env error)",
        )

    default_oracle = OracleSpec()
    g_by_id = {r.case_id: r for r in golden_results}
    c_by_id = {r.case_id: r for r in candidate_results}

    diffs: list[CaseDiff] = []
    missing: list[str] = []
    n_match = 0

    for cid in case_ids:
        g = g_by_id.get(cid, CaseResult.missing(cid))
        c = c_by_id.get(cid, CaseResult.missing(cid))
        oracle = oracle_by_id.get(cid, default_oracle)

        if g.status == "missing" or c.status == "missing":
            missing.append(cid)
            diffs.append(CaseDiff(
                case_id=cid, match=False,
                golden=g.to_dict(), candidate=c.to_dict(),
                reason=f"missing in {'golden' if g.status == 'missing' else 'candidate'} track",
            ))
            continue

        diff = compare_case_result(g, c, oracle)
        if diff.match:
            n_match += 1
        else:
            diffs.append(diff)

    n_total = len(case_ids)
    n_mismatch = len([d for d in diffs if not d.match])
    verdict: Any = "pass" if n_mismatch == 0 and len(missing) == 0 else "fail"

    return DifferentialVerdict(
        verdict=verdict,
        n_total=n_total,
        n_match=n_match,
        n_mismatch=n_mismatch,
        n_missing=len(missing),
        mismatch_cases=[d for d in diffs if not d.match],
        missing_cases=missing,
    )
