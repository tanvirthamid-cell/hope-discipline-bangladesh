# Hope at Home: Mothers' Expectations for the Future and Violent Child Discipline in Bangladesh

Replication code for the paper by **Labiba Tasnim**, **Najli Nawar Alam** and **Kasfia Tasnim**.

The study uses the Bangladesh Multiple Indicator Cluster Survey (MICS) 2019. It tests whether mothers' expectations for the coming year and their perceived change over the past year are associated with violent child discipline, independently of their current life satisfaction and happiness. The analytic sample is 26,650 mother–child pairs (children aged 5–14).

## Data

The MICS data are not included in this repository, because UNICEF does not allow them to be redistributed. They are free to download after registration:

- UNICEF MICS: https://mics.unicef.org/surveys (Bangladesh, MICS6, 2019)
- World Bank Microdata Library: https://microdata.worldbank.org/catalog/4147

Download the SPSS datasets and unzip them into one folder. The script uses `fs.sav`, `wm.sav`, `hl.sav`, `hh.sav` and `ch.sav`.

## Running the analysis

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
```

```bash
python analysis.py "path/to/Bangladesh MICS6 SPSS Datasets" output
```

```bash
python figures.py output figures
```

The analysis takes about a minute. `figures.py` draws the three figures from the tables in `output/`, so it also runs without the MICS data.

## Methods in brief

- **Survey design:** all estimates use the children's sample weights. Variances come from Taylor linearization over 128 strata and 3,220 primary sampling units, equivalent to R's `survey::svyglm`. Children outside the analytic sample stay in the design with zero contribution, so subpopulation variances are correct.
- **Models:** survey-weighted logistic regressions M1–M5 and a proportional-odds model of discipline severity.
- **Robustness checks:**
  - all caretakers instead of natural mothers only
  - "no response" on expectations kept as its own category
  - adjustment for child functional difficulty
  - leaving out one division at a time
  - an unweighted random-intercept logistic model (30-point Gauss–Hermite quadrature)
  - E-values

## Outputs

The `output/` folder holds the result tables reported in the paper.

| File | Contents |
| --- | --- |
| `sample_flow.csv` | Sample construction steps |
| `table1_characteristics.csv` | Table 1: weighted characteristics by mother's expectation |
| `prevalence_by_LS4.csv` | Table 2: prevalence of discipline outcomes with 95% CIs |
| `LS3_by_LS4_weighted_share.csv` | Joint distribution of past-year change and expectations |
| `odds_ratios.csv` | Adjusted odds ratios for models M1–M5, all outcomes |
| `wald_tests.csv` | Joint Wald F-tests |
| `AME_M2.csv` | Average marginal effects (percentage points) |
| `ordinal_severity_M2.csv` | Proportional-odds model of discipline severity |
| `M4_gap_by_wealth.csv` | Predicted gap by wealth quintile (expectations × wealth) |
| `robustness_LS4.csv` | Sensitivity analyses |
| `multilevel_M2.csv` | Random-intercept models and intraclass correlations |
| `evalues.csv` | E-values |
| `summary.json` | Design information and summary statistics |

The `figures/` folder holds each figure as PNG (300 dpi) and PDF.

| File | Contents |
| --- | --- |
| `figure1_predicted_probability` | Figure 1: adjusted probability of each outcome by mother's expectation |
| `figure2_two_time_frames` | Figure 2: past-year decline and expecting worse, by outcome |
| `figure3_sensitivity` | Figure 3: sensitivity analyses for severe physical punishment |
