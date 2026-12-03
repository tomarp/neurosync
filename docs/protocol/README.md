# Protocol

| Document | Status |
|---|---|
| [protocols.io record](https://doi.org/10.17504/protocols.io.rm7vz4e52lx1/v1) | **Authoritative.** Published retrospective account of the procedure as conducted |
| `protocol.md`, `protocol.pdf` | Planning document written before data collection. Kept for the record; some planned elements were not used (see below) |

## The procedure as conducted (February–March 2025)

Each of the 40 participants completed one seated session in the NEXT.ROOM test
chamber under red or blue ambient lighting, kept constant for the whole
session. The stage order was fixed:

| # | Stage | Programmed duration |
|---|---|---|
| 1 | Welcome and instructions | self-paced |
| 2 | Entry survey | self-paced |
| 3 | Acclimation | 150 s (160 s in the platform revisions of 5–7 March 2025) |
| 4 | Eyes-open resting baseline | 300 s |
| 5 | Verbal-semantic task, 10 Hz binaural-beat background audio | 10 items × 60 s |
| 6 | Post-task survey 1 | self-paced |
| 7 | Visuospatial task, 40 Hz binaural-beat background audio | 10 items × 60 s |
| 8 | Post-task survey 2 and session close | self-paced |

The participant-facing software that ran the sessions, and its timings, are
documented in the
[platform's version history](https://github.com/tomarp/neurosync-platform/blob/main/docs/version-history.md).
The platform's `neurosync-2025` protocol file encodes this table.

## Agreement across the project

| Fact | Platform (as run) | Dataset | Analysis pipeline | Papers |
|---|---|---|---|---|
| Stage order | 8 stages as above | 8 phases per session (`metadata/timeline_master.csv`) | Same 8 phases (`code/process/protocol_timeline.py`) | Same in AIA, JBE, BAE and ORE |
| Acclimation | 150 s (160 s on 5–7 March) | Median survey-to-survey interval fits about 150 s | Phase model uses 3.0 min (see note) | AIA, JBE and ORE: 150 s |
| Baseline | 300 s | — | 5.0 min | 300 s |
| Task blocks | 10 × 60 s, 10 Hz then 40 Hz | — | 11.17 min each (see note) | 10 × 60 s |
| Cohort | — | 40 sessions; 20 red, 20 blue; 10 per time-of-day stratum | Same | Same |

**Note on the pipeline's phase model.** The dataset records survey submission
times but no stage-change events, because the study-period platform did not
log them. `protocol_timeline.py` therefore reconstructs phases by dividing the
observed interval between two survey submissions in proportion to nominal
phase lengths. The model's lengths (3.0 min acclimation; 11.17 min per task
block, including instructions and transitions) are reconstruction weights,
not programmed durations. The Building and Environment results were computed
with them, so they are kept unchanged. Platform v2.0.0 logs every stage change
directly, so future studies won't need this reconstruction.

## Planned but not used

The planning document lists elements that were not part of the sessions as
run:

- a 5-minute acclimation (150 s was programmed);
- 3–4 minute "washout" periods with continued binaural audio around the
  surveys (the surveys were self-paced, and the background audio stopped at
  the end of each task block);
- a nature-sound condition (already commented out in the planning table);
- a cohort of 30–40 participants (40 completed);
- a session field for repeat visits, in the planning questionnaire (each
  participant had one session).

Use the protocols.io record or the table above when describing the procedure.
