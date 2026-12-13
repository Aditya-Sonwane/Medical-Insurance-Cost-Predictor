# Medical Insurance Cost Predictor

A machine learning project that estimates an individual's yearly medical insurance charges from age, sex, BMI, number of children, smoking status and region, with a Streamlit web app on top.

The user enters their details in a single form (height and weight are converted to BMI automatically) and receives the estimated yearly charges. The model is a tuned random forest regressor trained on 1,337 unique insured people.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-random%20forest-orange)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Limitations](#limitations)
- [Tech Stack](#tech-stack)


## Features

- Exploratory analysis and modelling in the original notebook.
- Single-page form: enter the details, press **Estimate cost**, read the result. Nothing about the result is shown until the user submits.
- Estimated yearly charges with the typical error for the person's group, plus the calculated BMI.
- Warning when an input lies outside the range of the training data.
- The model trains automatically on first launch if no saved model is found, and retrains if the saved model is from an older version of the code.

## Project Structure

```
medical-insurance-cost-prediction/
├── Medical_Insurance_Cost_Prediction.ipynb         # Analysis and modelling notebook
├── app.py                                          # Streamlit application
├── train.py                                        # Model comparison, tuning, evaluation, saves the model
├── requirements.txt                                # Python dependencies
├── src/
│   └── model.py                                    # Data loading, feature engineering, pipeline
├── data/
│   └── medical_insurance.csv                       # Insurance records
└── models/                                         # Created by train.py (model.joblib, metrics.json)
```

## Installation

Requires Python 3.9 or newer.

```bash
git clone https://github.com/Aditya-Sonwane/Medical-Insurance-Cost-Predictor.git
cd medical-insurance-cost-prediction

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

Train the model (about a minute), then start the app:

```bash
python train.py
streamlit run app.py
```

The app opens at `http://localhost:8501`. Running `train.py` first is optional: the app trains the model itself on first launch.

### Inputs

| Field | Values |
|---|---|
| Age | 18 – 64 years in the data |
| Sex | Female or male |
| Height and weight | Converted to BMI (15.96 – 53.13 in the data) |
| Children covered | 0 – 5 in the data |
| Smoker | Yes or no |
| Region | Northeast, northwest, southeast or southwest (US) |

### Output

Estimated yearly insurance charges in US dollars, as in the source data.

## Dataset

Public medical insurance cost dataset with seven columns: age, sex, BMI, children, smoker, region and charges (the target). The file contains 2,772 rows, but the records appear twice over: removing duplicates leaves 1,337 unique people, which is the dataset used for modelling.

## Methodology

1. **Cleaning:** duplicate records removed; no missing values.
2. **Features:** the notebook's engineered features are kept: age group, BMI category and smoker × BMI. They are computed inside the scikit-learn pipeline, so the app takes raw inputs.
3. **Preprocessing:** numeric features are standardised and categorical features are one-hot encoded.
4. **Split:** 80% training (1,069) / 20% test (268), `random_state=42`.
5. **Models compared:** linear regression, decision tree and random forest, the two tree models tuned with 5-fold cross-validation over the same grids as the notebook.
6. **Model selection:** the winner is chosen on cross-validated RMSE, so the test set is used only once, at the end. The final model is refit on all 1,337 records for the app.

## Results

Cross-validation on the training data:

| Model | Training R² | CV R² | CV RMSE |
|---|---|---|---|
| Predict the average | 0.000 | -0.003 | 11,706 |
| Linear regression | 0.835 | 0.828 | 4,816 |
| Decision tree (tuned) | 0.864 | 0.829 | 4,780 |
| **Random forest (tuned)** | **0.872** | **0.844** | **4,575** |

Selected model (`max_depth=5`, `min_samples_leaf=2`, 200 trees):

| Evaluation | R² | MAE | RMSE |
|---|---|---|---|
| Training | 0.869 | 2,319 | 4,235 |
| Test (268 people) | 0.901 | 2,407 | 4,257 |

Training and cross-validated R² are close, so the model is not overfitting. The test R² (0.901) is higher than the cross-validated value (0.844) because the test set is small (268 people) and happens to be an easy split; the cross-validated figure is the safer expectation for new people. Smoking status and age drive most of the prediction.

## Limitations

- **Small dataset.** About 1,300 people limits accuracy; errors of a few thousand dollars are typical.
- **US sample.** The data comes from a US sample, with US regions and dollar amounts; it should not be used to price insurance in other countries.
- **Limited inputs.** Health conditions, plan type and other factors that affect real premiums are not in the data.
- **Narrow range.** The model has seen adults aged 18 to 64; it cannot extrapolate beyond that.
- **Illustration only.** The estimate is not an insurance quote.

## Tech Stack

Python, scikit-learn, pandas, NumPy, joblib, Streamlit.

