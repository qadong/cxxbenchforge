"""
Pilot scope for PBT + differential integration (plan: 一期试点).

Exit criteria are documented in PILOT_EXIT_CRITERIA; instance list in PILOT_INSTANCE_IDS.
"""
from __future__ import annotations

# Suggested first-wave instances from build_success.jsonl review (easy property extraction).
PILOT_INSTANCE_IDS: tuple[str, ...] = (
    "libgeos__geos-1000",
    "libgeos__geos-1008",
    "libgeos__geos-1025",
    "CLIUtils__CLI11-1108",
    "CLIUtils__CLI11-1140",
    "CLIUtils__CLI11-1218",
    "symengine__symengine-2036",
    "symengine__symengine-1358",
    "boostorg__gil-621",
    "Viatorus__emio-71",
)

PILOT_EXIT_CRITERIA: str = """
Pilot succeeds for an instance when:
1. pbt_properties validates against the schema and lists at least one property.
2. G-only path: golden_patch + extra_test_patch (T*) apply cleanly in the project's Docker image
   (test_patch is not applied together with extra; extra is authored against the image baseline).
   Run build.sh as documented when present.
3. Optional differential: run_differential_evaluation returns status compared with
   expected match when candidate_patch is provided.
4. Artifacts: outputs/<instance_id>/ or equivalent contains pbt_properties.json,
   extra_test.patch (or merged into extra_test_patch field), and build.sh when Deps
   Agent produced setup steps.
"""
