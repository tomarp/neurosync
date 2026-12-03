#!/usr/bin/env python3
"""Run every analysis of the PBC paper (Building and Environment, BAE-D-26-05580).

Full chain: data/dataset -> shared processing (all streams, into data/processed)
            -> the six analyses below.
Outputs: studies/pbc_bae/data/      the paper's analysis matrix (row-level, not published)
         studies/pbc_bae/results/   tables, one folder per analysis
         studies/pbc_bae/figures/generated/   figures as drawn by the code

Examples (from the repository root):

    python studies/pbc_bae/run_analysis.py --list
    python studies/pbc_bae/run_analysis.py                    # dataset -> processing -> all analyses
    python studies/pbc_bae/run_analysis.py --from-processed   # analyses only, from existing data/processed
    python studies/pbc_bae/run_analysis.py --step pbc         # one analysis

Video processing (video_timecode, video_behavior) needs Tesseract and the
MediaPipe model and takes hours; see code/README.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parents[1] / "code"))

from workflow import PROCESSING_STEPS, Out, Step, _files, study_main  # noqa: E402

CODE = STUDY / "code"

STEPS: list[Step] = [
    Step("analysis_matrix",
         "Curated session-by-phase matrix (208 strict rows, 36 sessions) and secondary screening statistics",
         CODE / "analysis_matrix.py",
         [Out("results/research_curated_analysis_matrix.csv", "data"),
          *_files("results", ["research_dataset_evidence_table.csv", "research_feature_selection_summary.csv"],
                  "results/analysis_matrix"),
          Out("validation/research_analysis_validation_report.json", "results/analysis_matrix"),
          *_files("results", ["research_phase_descriptives.csv", "research_phase_contrasts.csv",
                              "research_baseline_relative_changes.csv", "research_condition_contrasts.csv",
                              "research_multimodal_correlations.csv",
                              "research_multimodal_repeated_measures_correlations.csv",
                              "research_qc_sensitivity.csv", "research_robust_findings_table.csv",
                              "research_manuscript_candidate_findings.csv", "research_key_findings_summary.csv"],
                  "results/screening"),
          Out("figures_svg/research", "results/screening/figures"),
          Out("report_fragments/research_results_fragment.html", "results/screening")],
         "data/research_curated_analysis_matrix.csv",
         lambda c: ["--bootstrap-iters", str(c.bootstrap_iters)]),
    Step("context", "Evidence hierarchy, lighting and environmental reporting, design dominance",
         CODE / "context.py",
         [*_files("revision5", ["evidence_hierarchy_framework_table.csv", "evidence_hierarchy_framework_table.md",
                                "lighting_metrology_raw_export_table.csv", "lighting_metrology_reporting_table.csv",
                                "environmental_reporting_table.csv", "condition_balance_pre_experiment_table.csv",
                                "high_confidence_filter_provenance_table.csv",
                                "condition_vs_phase_design_sensitivity_table.csv", "dominance_ols_aic_r2_table.csv",
                                "dominance_cluster_bootstrap_table.csv", "dominance_gee_sensitivity_table.csv",
                                "residualized_cross_modal_primary_results.csv",
                                "revision5_assets_validation_report.json"], "results/context")],
         "results/context/evidence_hierarchy_framework_table.csv",
         lambda c: ["--survey-pre-experiment", str(c.dataset / "survey_pre_experiment.csv"),
                    "--light-measurements-path", str(c.raw / "00_source_exports/light"),
                    "--bootstrap-iters", str(c.bootstrap_iters),
                    "--max-priority-features", "24", "--max-cross-modal-pairs", "25"]),
    Step("pbc", "Primary result: 140 phase- and condition-residualized physiology-behavior pairs",
         CODE / "pbc.py",
         [*_files("pbc", ["pbc_primary_residualized_associations.csv", "pbc_candidate_claims.csv",
                          "pbc_evidence_summary.csv", "pbc_feature_dictionary.csv",
                          "pbc_manuscript_results_narrative.md", "pbc_validation_report.json"], "results/pbc"),
          Out("figures_svg/pbc", "results/pbc/figures")],
         "results/pbc/pbc_primary_residualized_associations.csv",
         lambda c: ["--qc-tier", "strict", "--bootstrap-iters", str(c.bootstrap_iters),
                    "--min-rows", "30", "--min-sessions", "8"]),
    Step("figures", "Manuscript figures 1-5 and S1-S3, as drawn by the code",
         CODE / "figures.py",
         [Out("figures_svg/manuscript_final_candidates", "figures/generated"),
          Out("inventory/manuscript_final_candidate_figure_inventory.csv", "figures/generated"),
          Out("validation/manuscript_final_candidate_figures_validation_report.json", "figures/generated"),
          Out("report_fragments/manuscript_final_candidate_figures_fragment.html", "figures/generated")],
         "figures/generated/manuscript_final_candidate_figure_inventory.csv"),
    Step("summary", "Results narrative, captions, claims-and-evidence and supplementary tables",
         CODE / "summary.py",
         [Out("manuscript", "results/summary")],
         "results/summary/results_narrative.md",
         lambda c: ["--top-n", "8", "--max-supplementary-rows", "300"]),
    Step("robustness_revision2", "Revision 2 robustness: full-pipeline bootstrap, fixed effects, LOSO, permutation",
         CODE / "robustness_revision2.py",
         [Out("revision_robustness", "results/robustness_revision2")],
         "results/robustness_revision2/revision_pbc_robustness_summary.csv",
         lambda c: ["--matrix", str(c.extra["study"] / "data/research_curated_analysis_matrix.csv"),
                    "--outdir", str(c.cache / "revision_robustness"),
                    "--bootstrap-iters", "5000", "--permutation-iters", "10000", "--seed", "20261013"],
         passes_outputs_arg=False),
]


def main() -> int:
    return study_main(STUDY, STEPS, [s.name for s in PROCESSING_STEPS], __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
