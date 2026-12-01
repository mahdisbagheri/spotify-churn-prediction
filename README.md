# Spotify Churn Prediction

An exploratory binary classification project comparing NumPy Perceptron and Adaline implementations on an 8,000-record Spotify churn dataset.

## Pipeline
EDA, one-hot encoding, correlation analysis, random undersampling, standardization and model evaluation.

## Recorded results
| Model | Accuracy | F1 |
|---|---:|---:|
| Perceptron | 50.18% | 51.24% |
| Adaline | 49.22% | 49.34% |

Both models perform near chance. Undersampling preceded the train/test split, limiting external validity.

## Run
Install `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn` and `jupyter`. Place `spotify_churn_dataset.csv` beside the notebook and run all cells. The source CSV is not included.
