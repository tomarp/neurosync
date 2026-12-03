# code: shared processing

This code is used by every study. It turns the curated dataset into processed
features, one data stream at a time, and then joins the streams. Analyses that
belong to a single paper are in `studies/<paper>/code/` instead.

```text
code/
├── run_pipeline.py          run the processing: data/dataset → data/processed
├── workflow.py              engine shared by run_pipeline.py and the studies' run_analysis.py
├── prepare_dataset/         how data/raw became data/dataset (run once; already applied)
│   ├── clean_eeg_duplicates.py        remove repeated row blocks from Muse EEG exports
│   ├── convert_eeg_timestamps.py      convert EEG Unix timestamps to Europe/Rome local time
│   └── verify_dataset_against_raw.py  check every dataset file against the raw stages
├── process/                 one script per data stream (data/dataset → data/processed/<stream>/)
│   ├── discover_raw_files.py    raw_inventory      file inventory, stream availability, missing files
│   ├── session_metadata.py      session_metadata   session matrix: condition, time of day, modalities
│   ├── protocol_timeline.py     protocol_timeline  8 reconstructed protocol phases per session
│   ├── surveys.py               surveys            item tables, scores, change scores
│   ├── wearable.py              wearable           Empatica minute and phase features, artifacts
│   ├── eeg.py                   eeg                epoch QC and phase band powers
│   ├── video_timecode.py        video_timecode     OCR of the on-screen timecode, phase coverage
│   └── video_behavior.py        video_behavior     face, hand and pose features (MediaPipe)
├── integrate/
│   ├── multimodal.py            multimodal         session- and phase-level multimodal matrices
│   └── validate_multimodal.py   multimodal         consistency checks (320 phases, 40 sessions, 208 strict rows)
└── models/                  MediaPipe model weights (not published; see below)
```

## Running

Normally you don't run this folder directly: each study's `run_analysis.py`
runs the processing steps it needs first. To run the shared processing on its
own:

```bash
python code/run_pipeline.py --list            # steps, in order
python code/run_pipeline.py                   # all steps
python code/run_pipeline.py --step surveys    # one step
python code/run_pipeline.py --from multimodal # a step and everything after it
python code/run_pipeline.py --dry-run         # print commands only
```

The step order is `raw_inventory` → `session_metadata` → `protocol_timeline` →
`surveys`, `wearable`, `eeg`, `video_timecode` → `video_behavior` →
`multimodal` → `multimodal_checks`.

## How the engine works

The processing scripts were written to read and write one flat working folder.
For each step, `workflow.py` does three things:

1. copies the inputs the step needs from `data/processed/` into a temporary
   working folder;
2. runs the script there;
3. copies the results to `data/processed/<stream>/`.

Every output location is declared once, in `workflow.py` for these steps and in
`studies/<paper>/run_analysis.py` for a study. The scripts run with the
temporary folder named `outputs` as their working context, so their built-in
default paths (`outputs/matrices/...`) resolve there.

The processing logic is unchanged from the versions that produced the
published results, apart from three compatibility fixes made on 2026-12-03:

- `eeg.py` uses `np.trapezoid`, because `np.trapz` was removed in NumPy 2.
  The output is identical.
- `protocol_timeline.py` sets boxplot tick labels separately, because the
  `labels=` keyword was removed in Matplotlib 3.11. Only the QC figure is
  affected.
- `discover_raw_files.py` expects the actual dataset file names (for example
  `survey_pre_experiment.csv` instead of `survey_baseline.csv`). This affects
  the file inventory only.

Rerunning the surveys and EEG processing from the dataset reproduces the
stored outputs: byte-identical, or within 1e-6.

## Requirements

- Python 3.10 or newer: `python -m pip install -r requirements.txt`.
- `video_timecode` also needs Tesseract OCR (`brew install tesseract` on macOS).
- `video_behavior` also needs the MediaPipe `holistic_landmarker.task` model,
  saved as `code/models/holistic_landmarker.task`. Download it from the
  MediaPipe model distribution; it is not redistributed here.
