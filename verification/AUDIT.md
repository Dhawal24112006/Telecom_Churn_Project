# Reproduction audit

The Python scripts and notebook were run separately with Python 3.12.16 and the pinned numerical dependencies. The script run started in a new directory containing only code/ and data/. Its captured stdout is console.txt. The notebook ran from top to bottom using IPython. The HTML file embeds the notebook outputs and images.

- Fresh copies of the IBM GitHub CSV and UCI archive member were compared by SHA-256 with the bundled CSVs. Both matched.
- Rerunning the original analysis reproduced every original CSV and JSON result. The follow-up work leaves the primary model selection and test scores unchanged.
- All 46 revised CSV and JSON result files agreed byte for byte between the notebook and the independent script run.
- The verification script checked fold membership, absence of repeated UCI profiles across folds, model selection, all threshold trials, test confusion counts, ranking metrics, calibration calculations, call lists and the main sensitivity estimates.
- The 15 executed code cells completed without errors. The notebook, HTML and PNG exports each include eight figures. The paper uses the unmodified IEEEtran class supplied with the HealthCom2024 example. The four page paper contains five figures and four tables. The Beamer PDF has twelve pages including the cover. Four complete research papers accompany the raw CSVs.

The separate publication script reads the model outputs and reproduces three additional IBM comparisons, giving 49 result files in total. It also creates the figures in figures/publication/. Both PDFs compile with pdfLaTeX.

## Rechecking after extraction

Run the commands in README.md on a separate copy to regenerate every model output. To check the archive contents before rerunning anything, run the following from the project root on systems with GNU coreutils.

```bash
sha256sum -c SHA256SUMS.txt
```

The checksums refer to this export. PDF timestamps and other file metadata can change on recompilation. Repeated fits on other library versions or hardware can differ slightly. The included raw scores permit independent evaluation without retraining.
