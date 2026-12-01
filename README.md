# Spotify Customer Churn Prediction

Exploratory binary classification of customer churn using Perceptron and Adaline models implemented in NumPy.

## Dataset

The supplied CSV contains 8,000 observations and 12 columns, including a binary churn target. No missing values or duplicate rows were recorded.

## Pipeline

1. Inspect distributions, outliers and Pearson correlations.
2. Remove the user identifier and one-hot encode nominal variables (24 predictors).
3. Randomly undersample the majority class from 5,929 to 2,071 samples.
4. Stratified 80/20 split (3,313 training and 829 test records).
5. Fit StandardScaler on training data only.
6. Train Perceptron and Adaline with bipolar labels, LR 0.1 and a 100-epoch cap.

## Experimental results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Perceptron | 50.18% | 50.12% | 52.42% | 51.24% |
| Adaline | 49.22% | 49.16% | 49.52% | 49.34% |
| Majority baseline | 50.06% | — | — | — |

Individual feature correlations with churn were weak (absolute values below 0.021). Neither model demonstrated useful predictive discrimination on the balanced test set.

## Getting started

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook spotify_churn_analysis.ipynb
```

Place `spotify_churn_dataset.csv` alongside the notebook. The source CSV is not included; its real-world provenance is unverified.

## Limitations

Undersampling was performed before splitting, so the test set does not reflect original churn prevalence. A production evaluation should resample training data only and retain the natural test distribution.

## Recorded results visualization

![Recorded experiment comparison](figures/recorded_results.svg)

## Validation checks

```bash
pip install -r requirements.txt
python -m pytest -q
```

The tests check notebook syntax and selected numerical/model behavior without retraining on the full dataset.

### Dataset location

The standard data directory is `data/`. Set `PROJECT_DATA_DIR` to override it. The original dataset location remains supported for backward compatibility. Run from the repository root.
