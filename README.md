# NYC Airbnb Price Prediction
### Can machine learning support a competitive market-entry pricing strategy?

**Market analysis · Feature engineering · Regression modelling · Business decision support**

## Executive Summary

Madana Company, a hypothetical European hospitality management business specialising in premium furnished rentals, is considering expansion into New York City. The project investigates where the existing Airbnb supply is concentrated, how advertised nightly prices vary across property types and boroughs, and whether machine learning can provide a useful initial pricing benchmark.

| Key finding | Result |
|---|---:|
| Listing concentration in Manhattan and Brooklyn | ~84% combined |
| Mean entire-home nightly price in Manhattan | $227 |
| Mean entire-home nightly price in Brooklyn | $171 |
| Final historical Lasso test R² (log-price scale) | 0.6719 |

**Conclusion:** Manhattan and Brooklyn are natural starting points for competitive benchmarking, particularly for entire homes. The original Lasso experiment suggests that listing characteristics contain useful pricing information, but the model is not sufficiently validated to determine an exact launch price or justify expansion on its own.

## 1. Business Context

The case study assumes an established hospitality operator with more than ten years of experience and over 1,000 properties across France, Spain, Germany and the UK. Its proposed differentiation is professional management, design, reliability and compliance.

The analysis addresses three questions:

- Where is the existing short-term rental supply concentrated?
- How do location and accommodation type relate to advertised prices?
- Can a regression model provide an initial price estimate for a comparable listing?

This is an educational market-entry scenario, not an actual client engagement or a live market forecast.

## 2. Key Findings

### Market concentration and property mix

![Listing distribution by borough](reports/listing_share.png)

Manhattan and Brooklyn each account for approximately 42% of listings in the original presentation. Queens accounts for 12%, the Bronx 2% and Staten Island 1%. Rounded shares do not sum to exactly 100%.

Entire homes are more common than private rooms in Manhattan and Brooklyn. Private rooms are more common in Queens, the Bronx and Staten Island. Shared rooms are the least represented category. Listing counts measure supply, not bookings or guest demand.

### Pricing patterns

![Mean nightly prices by borough and room type](reports/price_heatmap.png)

| Room type | Bronx | Brooklyn | Manhattan | Queens | Staten Island |
|---|---:|---:|---:|---:|---:|
| Entire home/apartment | $124 | $171 | $227 | $139 | $123 |
| Private room | $57 | $73 | $107 | $69 | $58 |
| Shared room | $64 | $44 | $78 | $56 | $63 |

Manhattan has the highest mean price in every room category. Its entire-home mean is $56 higher than Brooklyn's (approximately 33%). These are descriptive averages, not recommended prices for individual properties.

### Safety-related indicators

The original analysis compared the geographic distribution of recorded crime counts with the distribution of listings. Manhattan was the only borough whose share of recorded crime was lower than its share of listings in the presentation. This is not a population-adjusted crime rate or evidence of perceived safety. The indicator requires time alignment and an appropriate exposure denominator before it can support location decisions.

## 3. Project Pipeline

```mermaid
flowchart LR
 A[Data collection] --> B[Cleaning and integration] --> C[Exploratory analysis] --> D[Feature engineering] --> E[Regression experiments] --> F[Model tuning] --> G[Pricing benchmark]
```

| Stage | Work performed |
|---|---|
| Data preparation | Clean Airbnb listing data and integrate crime-related information |
| EDA | Compare boroughs, room types, geographic patterns and price distributions |
| Feature engineering | Explore location, property characteristics, availability, reviews and proximity indicators |
| Model development | Compare six regression algorithms and alternative target transformations |
| Evaluation | Examine training and test scores, generalisation and tuning |
| Communication | Present market findings, model potential and improvement priorities |

## 4. Data & Features

The repository contains a prepared historical listing-level dataset: [`cleaned_airbnb_crime - Final.csv`](cleaned_airbnb_crime%20-%20Final.csv). The prediction target is advertised nightly price in USD, not realised revenue.

Candidate features explored include borough and neighbourhood, latitude and longitude, room type, bedrooms, bathrooms, availability, minimum nights, reviews, distance to landmarks and crime counts. The original feature-selection criteria were relevance, non-redundancy, predictive power, simplicity and sufficient variance.

The original raw inputs and their exact vintage are not independently verified here. The historical snapshot should not be treated as a current market dataset.

## 5. Machine Learning & Model Comparison

The table reports historical training and test regression scores (R²). KNN test and Decision Tree training scores are shown to four decimal places using the values supplied for this revision; other initial scores retain the presentation’s precision. These are historical experimental results; target transformations and evaluation configurations should be checked in the notebooks before making direct comparisons.

| Model | Train R² | Test R² |
|---|---:|---:|
| K-Nearest Neighbors | 0.18 | 0.3447 |
| Linear Regression | 0.17 | 0.36 |
| Decision Tree | 0.4848 | -0.62 |
| Random Forest | 0.79 | 0.39 |
| Lasso Regression | 0.46 | 0.46 |
| XGBoost Regression | 0.55 | 0.57 |

![Original model comparison](reports/model_comparison.png)

The decision tree's negative test R² indicates poor generalisation. Random Forest shows a substantial train–test gap. XGBoost has the strongest reported test score in this initial comparison, while Lasso has matching rounded train and test scores.

### Final historical experiment: Lasso Regression

The original project selected a tuned Lasso model, reporting a test R² of **0.6719 on the log-transformed price target**. L1 regularisation offers a useful approach to controlling model complexity. R² is not percentage accuracy, and the log-scale score cannot be interpreted as the proportion of dollar prices predicted correctly.

The historical tuning workflow requires further validation: target encoding must be fitted within each training fold, convergence should be checked, and MAE/RMSE should be reported on the original USD scale. No unverified dollar error is attributed to the historical Lasso model.

## 6. Business Impact & Recommendations

The analysis provides an initial framework for market screening and competitive pricing, rather than a final investment decision.

- Benchmark entire-home listings in Manhattan and Brooklyn first, while comparing acquisition and operating costs.
- Use borough and room-type averages as context, not as automatic launch prices.
- Validate property-level estimates against comparable listings and current market conditions.
- Confirm legal eligibility and short-term rental restrictions before evaluating any property.
- Combine price estimates with occupancy, operating costs and regulatory constraints to assess commercial viability.

No realised revenue uplift, profitability improvement or actual market-entry outcome was measured.

## 7. Tools & Technologies

Python · Jupyter Notebook · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · Seaborn

## 8. Project Structure

```text
NYC-Airbnb-ML/
├── Data Cleaning -Final.ipynb
├── EDA.ipynb
├── Test-Final.ipynb
├── Test-Final - Target eco.ipynb
├── Tuning.ipynb
├── cleaned_airbnb_crime - Final.csv
├── Nova pasta/
├── reports/                         # README figures and figure-generation script
└── README.md
```

Start with [EDA](EDA.ipynb), then review the [model experiments](Test-Final.ipynb), [alternative target experiments](Test-Final%20-%20Target%20eco.ipynb) and [tuning notebook](Tuning.ipynb). The [cleaning notebook](Data%20Cleaning%20-Final.ipynb) documents the preparation stage. The prepared CSV is available, but complete raw-to-model reproducibility has not been established. Some historical notebook paths may need adjustment.

## 9. Limitations & Future Improvements

- Historical listing prices do not establish demand, occupancy or achievable revenue.
- Reviews and availability may not be known when pricing a new property; restrict features to information available at prediction time.
- Use fold-safe preprocessing, a simple baseline, cross-validation and an untouched test set.
- Report MAE, RMSE and R² in USD, with error analysis by borough, room type and price band.
- Add amenities, property quality, check-in/out flexibility, seasonality and economic and social risk indicators.
- Validate on more recent data and evaluate geographic and temporal generalisation before deployment.

## 10. Conclusion

The tuned Lasso model provides a useful starting point for competitive pricing, but more comprehensive data are needed to improve its predictive performance. Additional information on property amenities, check-in and check-out flexibility, and economic and social risk factors could support more informed pricing decisions, help reduce risk and improve revenue potential. These benefits remain to be validated.

## 11. Project Presentation

[View the original project presentation on Canva](https://canva.link/21r2hn0f1j5mw7x).

## 12. Sources & Authors

- [Original project presentation](https://canva.link/21r2hn0f1j5mw7x), slides 4–11: source of the historical figures and model scores. README charts reproduce the slide values except for the two model scores shown at higher precision; they are not new model runs.
- [Project repository](https://github.com/anaisa-s/NYC-Airbnb-ML): notebooks and prepared data.

**Anaísa Sena** · **Madhuridevi Dharmaraj** — collaborative educational project.
