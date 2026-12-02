# Credit Card Fraud Detection

**English** | [Türkçe](README.tr.md)

Fraud detection on 284,807 transactions made by European cardholders over two days (492 frauds, 0.17%).
The project started as a logistic regression and statistical testing assignment for the "Statistics for Data Science"
course, and was later extended with:

- A time-based train / validation / test split (instead of a random split)
- A comparison of 5 models: Logistic Regression, Random Forest, XGBoost, XGBoost + SMOTE, LightGBM
- Evaluation with PR-AUC instead of accuracy, with 95% bootstrap confidence intervals
- A cost-based decision threshold (missed fraud amount + review cost)
- SHAP explanations of model decisions
- A FastAPI service (returning the 3 most influential features with every prediction), tests and a Dockerfile

## Results

### Model comparison

The first 60% of transactions are used for training, the next 20% for validation and the last 20% for testing. Model
and threshold selection were done on the validation set; the test set was used only at the very end.

| Model | Validation PR-AUC | Test PR-AUC | Training time |
| --- | --- | --- | --- |
| **XGBoost** (selected) | **0.784** | 0.792 | 2 s |
| Random Forest | 0.762 | 0.822 | 14 s |
| Logistic Regression | 0.757 | 0.748 | 0.3 s |
| XGBoost + SMOTE | 0.748 | 0.783 | 2 s |
| LightGBM | 0.742 | 0.710 | 1 s |

Random Forest scored higher on the test set, but I did not change the selection after looking at test results; XGBoost
was ahead on the validation set. With only 75 frauds in the test set, these differences are within the confidence intervals.
SMOTE did not add anything over class weighting.

### Selected model (XGBoost, threshold 0.94, test set)

| Metric | Value | 95% confidence interval |
| --- | --- | --- |
| PR-AUC | 0.792 | 0.695 – 0.871 |
| ROC-AUC | 0.977 | |
| Precision | 0.903 | |
| Recall | 0.747 | 0.645 – 0.840 |
| F1 | 0.818 | |

![Precision-recall curves](reports/figures/pr_egrileri.png)

### In money

The test period (roughly the last 8 hours) has 56,962 transactions with 75 frauds totaling €7,729.
I assumed every flagged transaction is reviewed by an analyst at a cost of €5 per transaction.

- The model flagged 62 transactions, 56 of which are actual frauds.
- Caught fraud amount is €4,095, review cost is €310.
- Net gain compared to using no model is **€3,785**, about half of the fraud loss.

The threshold is the value that minimizes total cost on the validation set:

![Cost by threshold](reports/figures/esik_maliyet.png)

The threshold changes with the review cost (selected on validation, measured on test):

| Review cost | Threshold | Test recall | Flagged transactions | Net gain |
| --- | --- | --- | --- | --- |
| €1 | 0.01 | 0.84 | 395 | €4,973 |
| €5 | 0.94 | 0.75 | 62 | €3,785 |
| €10 | 0.94 | 0.75 | 62 | €3,475 |
| €25 | 0.94 | 0.75 | 62 | €2,545 |

### Comparison with the first version

The logistic regression in the course project reached 97.5% accuracy, but on this dataset labeling every transaction
as "normal" already gives 99.8% accuracy. That model flagged 1,530 transactions and caught 90 frauds, so 94% of its alarms
were false. That is why the new version ignores accuracy and is evaluated on PR-AUC and cost.

### What does the model look at? (SHAP)

![SHAP summary](reports/figures/shap_ozet.png)

The most influential features are V4, V14, V12, V10 and V11. Low values of V14, V12 and V10 and high values of V4 increase
the fraud probability. Explanation for a single transaction:

![Single transaction explanation](reports/figures/shap_tek_islem.png)

## API

```bash
uvicorn api.app:app --reload
```

All endpoints can be tried at `http://127.0.0.1:8000/docs`.

| Endpoint | Description |
| --- | --- |
| `GET /saglik` | Service status, model name and threshold |
| `POST /tahmin` | Single transaction |
| `POST /toplu-tahmin` | List of transactions |

The input is the raw columns of the dataset: `Time`, `Amount`, `V1`…`V28`. Example response:

```json
{
  "olasilik": 0.9999,
  "supheli": true,
  "esik": 0.94,
  "nedenler": [
    {"ozellik": "V14", "etki": 4.524},
    {"ozellik": "V10", "etki": 1.315},
    {"ozellik": "V4", "etki": 1.213}
  ]
}
```

(`olasilik`: fraud probability, `supheli`: flagged, `esik`: threshold, `nedenler`: top features and their SHAP impact.)

With Docker:

```bash
docker build -t credit-card-fraud .
docker run -p 8000:8000 credit-card-fraud
```

## Running

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and put it in `data/`.

```bash
python -m src.egit      # trains the models, writes to models/ and reports/
python -m src.acikla    # SHAP figures
pytest                  # API tests
```

## Project structure

```
src/
  veri.py          data loading, features, time-based split
  modeller.py      compared models
  degerlendir.py   metrics, cost, threshold selection, bootstrap
  egit.py          training and comparison
  acikla.py        SHAP
api/app.py         FastAPI service
tests/             API tests
models/            trained model and threshold
reports/           results and figures, course report
notebooks/         statistical analysis from the course project
```

## Limitations

- Columns V1–V28 were transformed with PCA for privacy, so their meaning is unknown. SHAP explanations therefore stay at
  the level of "V14 is low"; in a real system they would be far more useful with meaningful features.
- The data covers only two days and the test set has 75 frauds, so the confidence intervals are wide.
- The cost curve is almost flat between 0.3 and 0.94, and the selected threshold is at the end of that flat region. The
  threshold should be checked again on a longer period.

## Statistical analysis (course project)

`notebooks/01_istatistiksel_analiz.ipynb` and `reports/istatistik_raporu.pdf` (in Turkish): logistic regression, a
confidence interval for accuracy using the binomial distribution, hypothesis testing and a central limit theorem demonstration.

## Author

Batın Dikilitaş, Kocaeli University, Artificial Intelligence and Machine Learning
