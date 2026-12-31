# Predicting customer churn in a telecom company using classification

**Dhawal  |  EE24BTECH11015  |  Machine Learning Term Project 2026**

## Start here

Open **report/Telecom_Churn_Report.pdf** for the four page IEEE paper and **slides/Telecom_Churn_Slides.pdf** for the twelve Beamer slides. Both documents include the student name and roll number. Open **Telecom_Churn.html** in a browser for a fully executed, offline view of the notebook, with code, charts and outputs. The four full-text papers are in **literature/**. Both raw CSVs are in **data/**. No login or network connection is needed to inspect the files after extraction.

The proposed IBM experiment is the primary benchmark. IBM describes a fictional company. The UCI Iranian Churn experiment adds operator records with a defined prediction gap. Each dataset has a separate model and evaluation. Combining their rows would mix different variable definitions and target timelines.

## Where to find the evidence

The report contains the complete methods and discussion. The slide deck can be read independently. The result files listed below are under results/IBM/ and results/UCI/ unless indicated.

| Question | Report page | Results |
| --- | --- | --- |
| Who is represented? | 1 and 2 | audit.json and training summaries |
| How well does each model rank customers? | 2 and 3 | cv_summary.csv and test_metrics.csv |
| Which customers would receive a call? | 3 | decisions.csv and budget_comparison.csv |
| How do weights and cutoffs interact? | 3 | matched_thresholds.csv and threshold_grid_all.csv |
| What did the IBM list miss? | 3 and 4 | IBM/shortlist_by_contract.csv, IBM/equal_budget.csv and IBM/list_overlap.csv |
| How stable is the comparison? | 3 | budget_intervals.csv and budget_bootstrap.csv |
| Are probabilities reliable? | 3 and 4 | probability_metrics.csv, calibration_parameters.csv and reliability.csv |
| Which predictors matter? | 4 | coefficients.csv and audit.json |

## Reproduce the results

Extract the archive first. From the folder containing this README, use Python 3.12. The original run used Python 3.12.16 and the library versions in requirements.txt. An isolated virtual environment is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/run.py
python code/check.py
python code/publication.py
```

On Windows, activate the environment with `.venv\Scripts\activate.bat` in Command Prompt. Installation needs access to a Python package index. Once installed, the scripts read only the local CSVs. Use a working copy if you want to preserve the original exported figures and tables. Training regenerates results/ and figures/. It does not edit the raw CSVs. The code checks their SHA-256 hashes before use.

For the notebook route, open **Telecom_Churn.ipynb** in Jupyter or Colab and run the cells in order. The notebook includes the model fits, eight original plots and diagnostics and can download the CSVs if missing. Using the archived CSVs avoids changes to upstream URLs. To regenerate the additional contract and call list comparisons after the notebook, run python code/publication.py. In an environment without a notebook interface, a command-line replay is available.

```bash
python -m pip install -r notebook-requirements.txt
jupyter nbconvert --execute --to notebook --output Replay.ipynb --ExecutePreprocessor.timeout=600 Telecom_Churn.ipynb
```

To recompile the report after editing the LaTeX, change into report/ and run `pdflatex Telecom_Churn_Report.tex` twice with a standard TeX Live installation. The uploaded HealthCom2024 template supplied IEEEtran.cls. Its example content was replaced with this study. To compile the presentation, change into slides/ and run pdflatex Telecom_Churn_Slides.tex twice. Keep figures/ beside both folders. The compilation commands require a standard TeX Live distribution with Beamer. The report contains the measured values from the included run. If you change the experiment, update the text and tables accordingly.

## What the files contain

| Path | Contents |
| --- | --- |
| code/run.py | Data checks, transformations, folds, model fits, threshold selection, holdout evaluation, outreach simulations and sensitivity analyses |
| code/diagnostics.py | Matched threshold search, probability checks, decision lists and paired bootstrap of precision at the top fifth |
| code/plots.py | Notebook charts in PDF and PNG |
| code/publication.py | Contract audit, list overlap, equal budget comparison and charts for the paper and slides |
| code/check.py | Reconstructs performance from row-level scores, checks folds and verifies outreach counts |
| data/SOURCES.md | Download links, provenance, licences and preprocessing definitions |
| literature/READING.md | Full citations and how each paper informed the study |
| results/IBM/ and results/UCI/ | CSV tables and a JSON audit for each independent run |
| report/ | IEEE paper, editable LaTeX source and original class file |
| slides/ | Twelve slides as PDF with Beamer source |
| SHA256SUMS.txt | File integrity hashes for the archive contents apart from the manifest itself |

## Reading the results

In each results folder, **audit.json** records sample sizes, selected model and cutoff, reference categories, numeric scales and the balanced logistic intercept. **scores.csv** has one row per raw record. The row_index counts from zero excluding the header. A profile groups identical retained inputs. Fold 0 is the test set. Folds 1 through 5 contain development scores made by models trained without that fold. Never pool test and development predictions to report final scores.

**Logistic** means balanced logistic regression, **Forest** means balanced random forest, and **Unweighted** means ordinary logistic regression. All are scores for churn. These raw scores may overstate risk. The separate probability tables evaluate a recalibration step. The selected row applies a threshold chosen on development data. Other model rows use 0.50. An always-stay predictor has no defined precision, which the CSV records as zero.

- cv_folds.csv and cv_summary.csv contain fold results and their means and sample standard deviations.
- test_metrics.csv contains ROC-AUC, average precision, precision, recall, F1, accuracy and confusion counts. TN means the customer stayed and received no flag. FP means the customer stayed but received a flag. FN means missed churn. TP means correctly flagged churn.
- validation_thresholds.csv contains all 91 development cutoffs. outreach.csv sorts the chosen model by descending score and breaks ties by original row. budget_comparison.csv holds the 20% budget fixed across models.
- coefficients.csv gives logistic coefficients and exponentiated odds ratios. Read them with the scale and reference levels in audit.json.
- Training-only summaries use size for group count, sum for number of churners and mean for churn rate.
- IBM/bootstrap.csv contains 2,000 paired stratified test resamples. IBM/unseen_profiles.csv removes test accounts with feature profiles seen in training.
- UCI/complaint_sensitivity.csv compares two forests on a separate split grouped on the nine common predictors. All_ten.csv and No_complaint_flag.csv contain that check's test scores.

**Interpretation boundary.** The 20% capacity and 0.005 validation AUC margin are study assumptions. The IBM task is retrospective. UCI records span one operator cohort. Neither test estimates the causal effect or profit of a retention intervention.

## Follow-up checks

The follow-up analyses reuse the same holdouts and preserve the original selections. Read them as exploratory. The primary scores in test_metrics.csv have not been replaced by the best-looking follow-up values.

- matched_thresholds.csv applies the same development F1 search separately to each model. threshold_grid_all.csv records the 91 trials per fit.
- decisions.csv orders the held-out customers by selected score and records the top-fifth flag, raw-score threshold flag and actual error category. The two decisions have different workloads.
- probabilities.csv gives raw and adjusted estimates for every test row. The calibration regression uses out-of-fold scores, clipped to [1e-9, 1−1e-9] before conversion to log odds. The recalibration fit uses C=1,000,000. The stored parameters reproduce the adjusted probabilities. The test set was never used to fit the calibration map.
- probability_metrics.csv reports mean score, observed rate, Brier score, log loss and AUC. The Training_rate row uses development prevalence for every test customer. reliability.csv groups the selected model's scores by decile and keeps equal scores together.
- budget_bootstrap.csv and budget_intervals.csv quantify uncertainty for the forest minus logistic precision difference at the same 20% contact budget. Each of 2,000 paired draws uses seed 2026 from one random stream per dataset. UCI resamples entire profile groups, so the number of customers per draw can change. Both models always rank the same sampled customers.
- verification/ contains a console log from a separate run and a short audit. The console log covers model fitting and numerical verification. The separate publication script uses the saved test scores without changing the models.


## Additional IBM comparisons

The two random sampling strategies in equal_budget.csv use expected counts calculated from the test prevalence in the eligible group. Both model rows use actual labels in a list of 282. In shortlist_by_contract.csv, a blank rate denotes a group with zero selected customers. In list_overlap.csv the reference list is balanced logistic regression. The changed column counts replacements. The removed and added columns count churners among the departing and incoming accounts, respectively.
