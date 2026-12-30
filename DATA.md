# Reproducible housing-price evaluation

The original notebook is exploratory. This standalone evaluator focuses on a five-feature comparison with a median-price baseline, a decision tree, and a random forest. It reports held-out MAE (USD) and R². It uses the same seeded 75/25 split for each model, fits missing-value imputation on training rows only, and records the dataset digest and validation membership digest. It does not tune hyperparameters against the validation set.

## Dataset

Obtain the labeled `train.csv` through the Kaggle Ames housing course competition, as used by the notebook. The repository does not contain the raw dataset; follow the dataset provider's access and redistribution terms. Do not commit your raw data or credentials.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python evaluate.py /path/to/train.csv --out evaluation.json
python -m unittest discover -s tests -v
```

An unlabeled competition test CSV cannot be evaluated by this script. Report the dataset SHA-256, seed, split sizes, package versions and all three model metrics when comparing runs. Preserve old reports and use a new output filename for a new run. Do not report synthetic test results as Kaggle evaluation results.

The unit tests use generated fixtures to check deterministic behavior and input validation. Real Ames dataset metrics have not been rerun here. A random holdout does not measure time-based or geographic generalization, and a low predicted price is not an investment recommendation.
