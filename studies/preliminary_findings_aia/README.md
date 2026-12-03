# Experiment design and preliminary findings (AIA conference)

**Paper:** *NEUROSYNC: Multimodal auditory stimulation under chromatic ambient
lighting: Experiment design and preliminary findings*. Submitted to and presented
at the 52nd National Conference of the Associazione Italiana di Acustica (AIA),
Perugia, 10–12 June 2026 (contribution 614). It was not published in the
proceedings. A Zenodo preprint is prepared (reserved DOI 10.5281/zenodo.24716757).

**What it reports:** the experimental design and first descriptive results of
the post-task surveys. The same aggregates are checked in detail against the
dataset in `../subjective_experience_ore/`.

## Chain: dataset → processing → analysis → results

```text
data/dataset/sessions/*/surveys/
   │  shared processing (code/): session_metadata, protocol_timeline, surveys
   ▼
data/processed/surveys/matrices/survey_item_long.csv
   │  code/survey_summary.py
   ▼
results/post_task_item_summary.csv     n, mean, SD, median of all 21 post-task items, per task block
results/post_task_response_counts.csv  response distribution of every item, per task block
```

Run it with `python studies/preliminary_findings_aia/run_analysis.py`.
Block 1 is the survey after the verbal-semantic task (10 Hz beats) and block 2
the survey after the visuospatial task (40 Hz). The pre-experiment survey,
which holds the health-screening items, is not used.

The questionnaire bar plots in the conference paper were made with a script
that was not preserved. The values they show are in the two tables above.

## Not published (working copy only)

| Folder | Contents |
|---|---|
| `manuscript/conference_paper_2026-04-10/` | Conference paper (DOCX, plus feedback and revised versions), figure, abstract-revision script, programme, slide template |
| `manuscript/preprint_package_2026-12-01/` | Zenodo preprint kit, an early draft of the ORE brief report, verification notes |
