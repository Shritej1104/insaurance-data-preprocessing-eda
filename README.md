# Insurance Data Preprocessing and EDA

Exploratory data analysis, cleaning, feature engineering and statistical feature selection on a public medical-insurance dataset (1,338 people, 7 columns), preparing it for a regression model of `charges`. A learning project in pandas, seaborn, scikit-learn and SciPy.

<p align="center">
  <img src="images/charges_boxplot.png" width="400" alt="Box plot: smokers' charges are far higher than non-smokers'">
  <img src="images/correlation_heatmap.png" width="360" alt="Correlation heatmap of age, BMI, children and charges">
</p>

## What the notebook does

1. **Inspect:** shape, types, summary statistics, null check (none).
2. **Clean:** removes 1 duplicate row (1,337 left).
3. **Encode:** `sex` → `is_female`, `smoker` → `is_smoker` (0/1); one-hot encoding for `region`.
4. **Engineer:** a `bmi_category` feature (underweight / normal / overweight / obese), one-hot encoded.
5. **Scale:** `StandardScaler` on age, BMI and number of children.
6. **Select features:** Pearson correlation with `charges` for every feature, and a chi-square test of each binary feature against charge quartiles.

## Findings

| Feature | Pearson r with charges | Chi-square p-value |
|---|---|---|
| is_smoker | 0.79 | < 0.001 |
| age | 0.30 | — |
| bmi | 0.20 | — |
| bmi_category_Obese | 0.20 | 0.054 |
| region_southeast | 0.07 | 0.001 |
| is_female | −0.06 | 0.016 |

Smoking dominates: median charges are about $34,500 for smokers vs $7,300 for non-smokers. The final dataset keeps age, sex, BMI, children, smoker, south-east region and the obese flag. The obese flag is kept for its correlation, although its chi-square result (p = 0.054) is just above the 0.05 threshold.

<p align="center"><img src="images/bmi_histogram.png" width="420" alt="BMI histogram with category boundaries at 18.5, 24.9 and 29.9"></p>

## Run it

```bash
pip install -r requirements.txt
jupyter notebook insurance_eda.ipynb
```

## Data

`insurance.csv` is the widely used public "Medical Cost Personal" dataset from Kaggle (age, sex, BMI, children, smoker, region, charges). Check the dataset page for its licence before reusing it.

## Changelog

- Dec 2026: fixed a cell that converted the whole table to integers, which truncated BMI before categorisation and rounded charges; it now converts only the 0/1 dummy columns. Results above come from the re-run notebook. Figures regenerated from the data.

## Licence

MIT for the code — see [LICENSE](LICENSE). The dataset is not covered; see its Kaggle page.
