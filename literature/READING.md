# Readings and their role in the project

## 1. Telecom modelling

Ahmad, A. K., Jafar, A., & Aljoumaa, K. (2019). Customer churn prediction in telecom using machine learning in big data platform. Journal of Big Data, 6, 28. [Article and DOI](https://doi.org/10.1186/s40537-019-0191-6) · [Publisher PDF](https://link.springer.com/content/pdf/10.1186/s40537-019-0191-6.pdf)

The article studies SyriaTel data and tree-based classifiers. The authors use connections among subscribers as additional predictors. This motivated the forest comparison and highlighted a limit of the present project. The two customer tables contain no call graph, so a direct comparison with their reported AUC would mix different inputs, populations and outcomes.

## 2. Evaluation under imbalance

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLOS ONE, 10(3), e0118432. [Article and DOI](https://doi.org/10.1371/journal.pone.0118432) · [Publisher PDF](https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0118432&type=printable)

The paper explains how positive predictive value helps show the cost of false positives under imbalance. In this project, a false positive uses a call. The report therefore pairs ROC curves with precision–recall curves, average precision and explicit contact counts. Average precision depends on prevalence, so the meaningful comparisons are within each dataset.

## 3. Balancing strategies in telecom

Sikri, A., Jameel, R., Idrees, S. M., & Kaur, H. (2024). Enhancing customer retention in telecom industry with machine learning driven churn prediction. Scientific Reports, 14, 13097. [Article and DOI](https://doi.org/10.1038/s41598-024-63750-0) · [Publisher PDF](https://www.nature.com/articles/s41598-024-63750-0.pdf)

The authors compare class-ratio changes and resampling strategies on telecom data. Their article uses a different schema, including a state code. This project keeps the natural customer mix for evaluation and changes class weights during fitting. The additional comparison at independently tuned thresholds asks how much of the apparent recall advantage depends on the boundary chosen. The unweighted IBM logistic model found 208 churners at 0.50 and 285 at its development-selected cutoff of 0.29.

## 4. Calibration

Van Calster, B., McLernon, D. J., van Smeden, M., Wynants, L., & Steyerberg, E. W. (2019). Calibration: the Achilles heel of predictive analytics. BMC Medicine, 17, 230. [Article and DOI](https://doi.org/10.1186/s12916-019-1466-7) · [Publisher PDF](https://link.springer.com/content/pdf/10.1186/s12916-019-1466-7.pdf)

This methodological paper uses clinical examples. Its distinction between agreement in the mean and agreement at different levels of risk also applies to customer churn. That distinction motivated the report's comparison of the average estimates with observed prevalence, the Brier scores and the grouped calibration plots. The decile summaries are descriptive. Individual UCI groups contain only about 63 records, so apparent local deviations are uncertain.

All four PDFs are the unmodified open-access publisher versions. Their authors and licence notices appear in the files. The numbered report citations for the papers are [1], [2], [3] and [6]. The dataset references [4] and [5] appear in data/SOURCES.md.
