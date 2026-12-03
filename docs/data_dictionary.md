# Data dictionary: NEUROSYNC curated session dataset

This describes every file type in `data/dataset/sessions/<session_id>/` and
`data/dataset/metadata/`.
Sampling rates were measured from the files (session P02_red_t1 for Empatica,
all 40 sessions for EEG). A unit is stated only where the files, the device
export or the pipeline code establishes it.

## Identifiers

| Field | Format | Meaning |
|---|---|---|
| `session_id` | `P<nn>_<red|blue>_t<1-4>` | One experimental session; 40 sessions, one per participant |
| `participant_id` | `P01`–`P40` | Pseudonymous participant. The raw survey exports use `S01`–`S40` for the same people |
| `light_condition` | `red` / `blue` | Chromatic lighting condition of the session |
| `time_cluster_code` | `t1`–`t4` | Time of day of the session start (see `metadata/time_cluster_reference.csv`): t1 early, t2 late morning, t3 mid-afternoon, t4 late day |

## `sessions/<session_id>/physiology/`

| File | Columns | Rate | Values |
|---|---|---|---|
| `acc.csv` | `datetime`, `x`, `y`, `z` | 64 Hz | Empatica 3-axis acceleration in raw integer counts. The pipeline converts counts to g (see `04_run_empatica.py`) |
| `bvp.csv` | `datetime`, `values` | 64 Hz | Empatica blood-volume pulse, unitless photoplethysmography signal |
| `eda.csv` | `datetime`, `values` | 4 Hz | Empatica electrodermal activity, as exported; the unit is not recorded in the file |
| `temp.csv` | `datetime`, `values` | 1 Hz | Empatica skin temperature; values of 29–32 are consistent with °C, which the pipeline assumes |
| `eeg.csv` | `Timestamp`, `TP9`, `AF7`, `AF8`, `TP10` | ~250 Hz (nominal 256) | Muse 4-channel EEG, de-duplicated (see `data/raw/02_eeg_deduplicated/`) |

Timestamps:

- **Empatica `datetime`** is UTC with one-second resolution, so several rows
  share the same stamp. The row order within a second gives the sample order.
- **EEG `Timestamp`** is local Europe/Rome time with microseconds and UTC
  offset, converted from Unix seconds.

The P01 EEG is incomplete (500 rows), and `metadata/session_index.csv` marks it
`has_eeg = 0`.

## `sessions/<session_id>/surveys/`

| File | Rows | Contents |
|---|---|---|
| `survey_pre_experiment.csv` | 1 | Background and baseline state: demographics, screening, fatigue, mood, thermal sensation |
| `survey_post_task1.csv` | 1 | Post-task survey after task block 1 (verbal-semantic, 10 Hz beats) |
| `survey_post_task2.csv` | 1 | Post-task survey after task block 2 (visuospatial, 40 Hz beats) |

- Columns are the Google Forms questions in normalized snake_case. Responses
  keep their scale labels, for example `3: Neutral`.
- `timestamp` is the local form-submission time in `M/D/YYYY H:MM:SS` format.
- The blank instruments are in `docs/instruments/`, and the
  pipeline's item dictionary is
  `data/processed/surveys/matrices/survey_item_dictionary.csv`.
- The column `light_condiiton` keeps the misspelling of the original export.

`data/dataset/survey_pre_experiment.csv` has the same columns plus
`participant_id`, with one row per participant.

**Timestamp correction for P03 and P05.** These two participants filled in the
pre-experiment survey after their session.
The experiment log records the adjustment: "missed survey1 … time_adjusted".
Their per-session `survey_pre_experiment.csv` sets the timestamp to the session
start, and their answers are unchanged. The combined
root table keeps the raw timestamps. The pipeline reads the per-session files
for timing, and the combined table only for answers.

## `sessions/<session_id>/video/`

| File | Contents |
|---|---|
| `session_video.mkv` | Webcam recording of the session. Seven sessions (P01, P10, P17, P19, P21, P23, P40) were merged from 2–3 segments (see `metadata/video_merge_manifest.csv`). The top-left overlay shows a timecode that the pipeline reads by OCR |

## `sessions/<session_id>/metadata/`

| File | Contents |
|---|---|
| `session_manifest.json` | Session ID, participant, light condition, date, local start time, time cluster, modalities present, merged video segments |
| `timeline_anchors.csv` | Timestamps used to reconstruct the protocol phases (session start, survey submissions) |
| `modality_inventory.csv` | Which modality files are present |

## `metadata/` (all sessions)

| File | Rows | Contents |
|---|---|---|
| `session_index.csv` | 40 | One row per session, with presence flags per modality (`has_survey_baseline` refers to the pre-experiment survey) |
| `timeline_master.csv` | 320 | Eight reconstructed protocol phases per session: start, end, duration, deviation from protocol, timing model, QC flag |
| `timeline_summary.csv` | 40 | Session-level timeline: start, survey submissions, end, anchor status |
| `timeline_anchors_master.csv` | 200 | All timeline anchors, with source |
| `modality_inventory_master.csv` | 360 | All modality presence records |
| `time_cluster_reference.csv` | 4 | Hour boundaries of the time clusters |
| `video_merge_manifest.csv` | 40 | Video segments merged into each session video |

## Provenance

How each file relates to the raw data is checked by
`code/prepare_dataset/verify_dataset_against_raw.py`.
The latest report is in `data/provenance/`.
