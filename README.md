# Amazon Review Sentiment Classification

Large-scale NLP classification model that predicts Amazon product star ratings (1–5) from review text using **PySpark** and **Spark MLlib**. Trained on **1.3M+ verified reviews** from the Amazon Musical Instruments dataset.

## Overview

Predicting a product's star rating from its review text is a challenging multiclass classification problem — a 1-star and 2-star review can use similar negative language, and 4-star vs 5-star reviews are often nearly indistinguishable. This project tackles that problem at scale using Apache Spark's distributed computing framework.

We processed over 1.3 million reviews, engineered NLP features including TF-IDF vectors and N-grams, and evaluated six models with hyperparameter tuning via grid search and 5-fold cross-validation. The best model — **Logistic Regression** — achieved **80.5% test accuracy** on the 5-class problem.

## Results

| Model | Accuracy | Notes |
|-------|----------|-------|
| **Logistic Regression** | **80.5%** | Best overall; tuned regularization + elastic net |
| Linear Regression | 73.9% | Baseline continuous prediction, rounded to class |
| Naive Bayes | ~9% | Poor fit for this feature space |
| Decision Tree | — | Limited by memory on full dataset |
| Random Forest | — | Limited by memory on full dataset |
| Multilayer Perceptron | — | Limited by memory on full dataset |

> Tree-based and neural models were evaluated on reduced subsets due to Spark memory constraints. Logistic Regression scaled best to the full 1.07M training set.

## Repository Structure

```
amazon-review-classification/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── notebooks/
│   ├── FinalModel_80.ipynb        # Main pipeline — Logistic Regression (80.5%)
│   ├── FinalLinearModel.ipynb     # Linear Regression baseline (73.9%)
│   └── TreeModelsTesting.ipynb    # Tree models & MLP experiments
└── docs/
    └── ENSF 612 Final Report.pdf  # Full project report
```

## Pipeline Architecture

```
Raw JSON → Pandas → CSV → PySpark DataFrame
    ↓
Data Cleaning (drop columns, cast types, filter verified reviews)
    ↓
Feature Engineering
  ├── Lowercase text
  ├── Combine summary + review text
  ├── Word count & punctuation count
  └── Temporal features
    ↓
NLP Pipeline (Spark ML)
  ├── Tokenizer
  ├── StopWordsRemover
  ├── N-gram (bigrams)
  ├── CountVectorizer
  └── IDF (TF-IDF)
    ↓
Feature Assembly → VectorAssembler
    ↓
Model Training (5-fold Cross-Validation + Grid Search)
    ↓
Evaluation (Accuracy, Confusion Matrix, Per-class Metrics)
```

## Key Design Decisions

- **Verified reviews only**: Filtered to verified purchases to reduce noise from sarcastic, joke, or fraudulent reviews.
- **Combined text fields**: Concatenated `summary` and `reviewText` into a single text column for richer TF-IDF representations.
- **Bigram N-grams**: Captured two-word phrases (e.g., "not good", "highly recommend") that carry more sentiment signal than unigrams alone.
- **Elastic net regularization**: Grid-searched over `regParam` and `elasticNetParam` for the Logistic Regression model to balance L1/L2 penalties.

## Best Hyperparameters

Found via 5-fold cross-validation on 13,415 records (full grid search on larger sets exceeded memory):

| Parameter | Value |
|-----------|-------|
| `regParam` | 0.001 |
| `elasticNetParam` | 0.6 |

Final model trained on **1.07M samples**, tested on **270K samples**.

## Dataset

The [Amazon Musical Instruments Reviews](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) dataset contains product reviews from Amazon. We used the full JSON dump with 1.3M+ records.

> **Note**: The dataset is not included in this repository. Download it from the link above and update the file path in the notebooks.

## Getting Started

```bash
# Clone the repository
git clone https://github.com/chernoffj-arc/amazon-review-classification.git
cd amazon-review-classification

# Install dependencies
pip install -r requirements.txt

# Open notebooks
jupyter notebook notebooks/
```

Notebooks were developed in **Google Colab** with PySpark. For local execution, ensure Java 8+ is installed (required by Spark).

## Technologies

- **PySpark** & **Spark MLlib** — distributed data processing and ML
- **Spark SQL** — data transformations at scale
- **NLP**: Tokenization, TF-IDF, N-grams, stop word removal
- **scikit-learn** — supplementary metrics
- **pandas** — initial data loading
- **matplotlib / seaborn** — confusion matrices and visualizations

## Academic Context

This project was completed as part of **ENSF 612: Big Data** during the MEng in Software Engineering at the University of Calgary (2023–2024).

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
