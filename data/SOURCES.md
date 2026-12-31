# Dataset provenance and use

## IBM.csv

IBM, Telco Customer Churn, 7,043 rows and 21 columns. This is the original 21-column CSV supplied in the proposal, saved without modifying its contents. The separate Kaggle variant was not merged. IBM describes the company as fictional and defines the outcome as departure within the last month.

- [Original file](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
- [IBM sample definition](https://www.ibm.com/docs/en/cognos-analytics/12.1.x?topic=samples-telco-customer-churn)
- [Project repository](https://github.com/IBM/telco-customer-churn-on-icp4d) and its [Apache 2.0 licence](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/LICENSE), included as IBM-LICENSE.txt.

Churn=Yes maps to 1 and No to 0. The account identifier is excluded. Tenure measures months. MonthlyCharges and TotalCharges are billing amounts. The other features are categories. The script verifies that the 11 blank total charges are at zero tenure before assigning zero. Underlying phone and internet service indicators distinguish unavailable add-ons from a choice to decline them.

## UCI.csv

Iranian Churn [Dataset] (2020). UCI Machine Learning Repository. [DOI 10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). Distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original Customer Churn.csv from the [downloadable archive](https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip), renamed with unchanged bytes. Attribution applies to analyses and figures derived from this dataset.

[Repository documentation](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) describes a 12-month sample of 3,150 customers. Predictors cover the first nine months. Churn=1 means churn at month 12. The CSV has 13 candidate inputs and a label. It contains no customer identifier. Rows remain in original order.

Repeated whitespace in column names is normalized in memory. Complains is 1 for a complaint and 0 otherwise. Tariff Plan uses 1 for pay-as-you-go and 2 for contract. Age Group is treated categorically. The observed Charge Amount codes are used as ordered numeric values without assuming units of currency. Status, Age and Customer Value are omitted as explained in the report. Raw data files remain unchanged.
