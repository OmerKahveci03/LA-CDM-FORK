# Final paper (CAI6734)

`main.tex`: the paper in ICML 2026 format; `references.bib`; `figures/` (made by
`python scripts/plot_paper.py --out-dir final_paper/figures` from recorded aggregate results, no
patient data).

## Compile

1. The official ICML 2026 style files are already here (from
   https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip, dated 2025-11-07):
   `icml2026.sty`, `icml2026.bst`, `algorithm.sty`, `algorithmic.sty`, `fancyhdr.sty`. The kit's example
   paper is in `icml_kit_reference/` for reference (not needed to compile).
2. On Overleaf, upload this whole folder (or at least `main.tex`, `references.bib`, `figures/` and the
   five style files, all at the top level except `figures/`).
3. Locally: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.

`main.tex` uses `\usepackage[preprint]{icml2026}`: author names are shown and the footer does not claim
the paper appeared in the ICML proceedings.

## Still to do (marked `\todo{...}` in red in the PDF)

- **Authors:** Omer Kahveci, Piyush Chaudhari, Edward Kemp, and the corresponding email (done). Still
  needed: shared-authorship symbols (`[equal]` plus a footnote) if any authors share a position.
- **Author Contributions:** Piyush Chaudhari's contribution.
- **Acknowledgements:** Dr. Liu and the group, if appropriate.
- **A7** (solo DA) results in Section 5.6, once the test run finishes. (H3d is done.)
- **References marked `TODO: verify`** in `references.bib` (DiagGym, Sequential Diagnosis, the
  Contrastive-LM blog post, the Liu et al. author list, the LA-CDM venue): confirm titles and authors
  before submitting. Hager et al. and LDTL have been checked against their sources.
- Check the page count after compiling (target 7–9 pages). If it is short, the natural additions are an
  appendix figure (the H4 validation curves, `weekly_reports/week_9/h4_validation.png`) or a short
  per-disease analysis.
