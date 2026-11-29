# Final project presentation

Copied on November 29, 2026 from Piyush Chaudhari's repository
https://github.com/pc-piyush/LA-CDM-PC, folder `Final/slides/`, commit `fc5769e`
("slides first draft added"). Changes made here are not synced back.

- `slides.qmd` + `uf.scss`: the talk (Quarto revealjs, 40 slides, about 34 min; slide 18, the baseline's
  training curves, was added here and uses `figs/baseline_training.png`, copied from
  `weekly_reports/week_7/validation_overview.png`, not made by `make_figs.py`). Speaker notes with
  timings: press S in the browser. `slides.md` is a plain-Markdown version.
- `methods.qmd`: the theory behind every method, keyed by slide number (`methods.html`, `methods.pdf`).
- `make_figs.py` (charts) and `make_diagrams.py` (SVG diagrams) regenerate `figs/`. The numbers are
  written into the scripts; they read no patient data.
- Build: `quarto render slides.qmd` gives a self-contained `slides.html`.
