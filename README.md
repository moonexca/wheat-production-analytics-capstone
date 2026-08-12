# Wheat Production Analytics

Leakage-safe modelling and statistical analysis of wheat yield using agronomic,
operational, economic, and environmental variables.

## At a glance

- **Problem:** estimate crop yield and identify decision-relevant drivers.
- **Data:** 900 observations with region, weather, soil, input, pest, cost, and
  satisfaction variables.
- **Methods:** exploratory analysis, hypothesis testing, PCA/LDA in the historical
  notebook, plus a corrected cross-validated regression benchmark.
- **Stack:** Python, pandas, scikit-learn, scipy, statsmodels, matplotlib, seaborn.
- **Validation:** median baseline, ridge regression, and random forest under the
  same five-fold split.

## Headline result

The median baseline achieved the lowest cross-validated RMSE (`1.6999 tons/ha`).
Ridge regression (`1.7184`) and random forest (`1.7453`) did not improve on it,
and both produced negative mean R². Once target-derived features are removed,
this dataset does not provide credible evidence of useful out-of-sample yield
prediction. That is the technically important result.

![Leakage-safe model comparison](results/model_comparison.png)

## Why the portfolio model differs from the academic notebook

The historical notebook engineered several useful descriptive variables from
`Crop Yield (tons/ha)`, including fertilizer efficiency, climate efficiency,
profit, and cost per ton. Those variables are valid for retrospective business
analysis, but they cannot be used to predict the yield from which they were
calculated.

The portfolio pipeline therefore uses only source variables that do **not**
contain the target algebraically. This produces more modest, but defensible,
performance. The exact metrics are committed in
[`results/model_metrics.csv`](results/model_metrics.csv).

## Reproduce the corrected benchmark

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.modeling
pytest -q
```

## Repository map

- [`src/modeling.py`](src/modeling.py): leakage-safe preprocessing, models, and CV
- [`tests/test_modeling.py`](tests/test_modeling.py): feature-contract and smoke tests
- [`results/`](results): reproducible metrics and comparison chart
- [`Hdip_ADRIANA_SOLEDAD_YASH_2025.ipynb`](Hdip_ADRIANA_SOLEDAD_YASH_2025.ipynb):
  historical academic workflow and narrative
- [`Report_HdIP_Adriana_Soledad_Yash.docx`](Report_HdIP_Adriana_Soledad_Yash.docx):
  submitted report
- [`wheat_production_data.xlsx`](wheat_production_data.xlsx): source dataset

## Interpretation and limitations

- Cross-validation estimates generalisation within this dataset; it is not proof
  of performance across future growing seasons or new geographies.
- The dataset does not provide a natural temporal or farm-level grouping, so a
  shuffled five-fold benchmark is used and stated explicitly.
- Outcome-derived ratios remain useful for descriptive analysis, but are excluded
  from predictive features.
- No causal claim is made from feature importance or association alone.

## Author

**Soledad Yash** · Dublin, Ireland<br>
[LinkedIn](https://www.linkedin.com/in/soledad-yash) ·
[GitHub](https://github.com/moonexca)

Academic context and responsible-use notes are available in
[`ACADEMIC_USE_AND_IP.md`](ACADEMIC_USE_AND_IP.md) and
[`AI_USE_DISCLOSURE.md`](AI_USE_DISCLOSURE.md).
