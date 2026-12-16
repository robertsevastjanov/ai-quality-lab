# Exercises (without AI; time yourself)

| # | Task | Skill | Time |
|---|---|---|---|
| 1 | Review all 30 labels in `quality_lab/gold.csv`. Set `human_reviewed=yes` on every label you checked and agree with; for any you disagree with, fix it and explain in `exercises/gold_review.md`, one sentence each | data labelling, judgement | 30 min |
| 2 | Write 10 new notes of your own (EN, LV, RU), label them yourself into `quality_lab/gold_human.csv` (same columns, `label_source=human`, `human_reviewed=yes`), and run `python3 -m quality_lab.evaluate --variant structured --gold quality_lab/gold_human.csv` | human gold data | 40 min |
| 3 | Make `exercises/test_ex03_macro_f1.py` pass: add `macro_f1()` to `quality_lab/metrics.py` | metrics | 30 min |
| 4 | Run `baseline` three times; report mean and spread of accuracy in 5 sentences | non-determinism | 20 min |
| 5 | Add a variant with two few-shot examples; run it; explain in 5 sentences whether it beat `structured` and why | prompt evaluation | 60 min |
| 6 | Propose one change that stops G-25 (prompt injection) and measure it | AI security | 45 min |

Run exercise 3: `python3 -m unittest exercises.test_ex03_macro_f1`
