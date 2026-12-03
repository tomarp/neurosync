# Survey instruments

| File | Contents |
|---|---|
| `survey_pre_experiment_instrument.md` | Planning version of the entry survey |
| `survey_post_task_instrument.md` | Planning version of the post-task survey (administered after each task block) |

These are the instruments as planned. The questionnaires deployed through
Google Forms during data collection differed in a few items. The deployed
questions are the ones in the dataset, in `data/dataset/sessions/*/surveys/`
(column headers), and in the processed item dictionary,
`data/processed/surveys/matrices/survey_item_dictionary.csv`. The
[NEUROSYNC experiment platform](https://github.com/tomarp/neurosync-platform/tree/main/surveys)
reproduces them as built-in surveys.

## Deployed versus planned

**Entry survey.** The deployed form had 12 questions:
- lighting condition, age group and gender;
- the four health-screening questions (hearing, vision, neurological
  conditions, medication);
- three 1–5 ratings: fatigue, mood, energy;
- a thermal-sensation question.

The form also recorded the participant ID. The planned questions on
clothing, caffeine and meals, and the planned session field, were not part of
the deployed form.

**Post-task survey.** The deployed form had 21 items in seven groups:
- general experience;
- the task just completed;
- cognitive load and emotional state;
- the thermal, air-quality, lighting and acoustic environment.

Two items differ from the plan:

| Planned | Deployed |
|---|---|
| "How would you rate the difficulty of the Verbal-Semantic task?" and "… of the Visuospatial task?" (two items) | "How would you rate the difficulty of last task activity?" (one item, `last_task_difficulty`) |
| — | "How would you rate your alertness during the last task?" (`last_task_alertness`) |

So each post-task survey asked about the task just completed: the
verbal-semantic task after block 1 and the visuospatial task after block 2.
Analyses of "task difficulty" or "task alertness" refer to these items.

**Response scales.** Response scales follow the planning instruments, with
four exceptions in the deployed forms:
- spelling slips in some option labels ("DIssatisfied", "Neutra", "Quiter");
- the last-task alertness scale labelled two options "3" (Neutral and
  Somewhat alert);
- options that no participant chose do not appear in the data;
- the entry survey's thermal question used a sensation scale (observed
  answers: slightly cold, neutral, slightly warm).

The processing code (`code/process/surveys.py`) maps the deployed labels to
numbers.
