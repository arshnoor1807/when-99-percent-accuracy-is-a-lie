# When 99% Accuracy Is a Lie

A machine learning project exploring class imbalance through a fraud detection problem.

Can a model achieve 97.5% accuracy and still fail to detect a single fraudulent transaction? This project explores exactly that.

## About the project

I used a synthetic dataset generated with Scikit-learn's `make_classification()` to experiment with imbalanced classification.

- 2,000 observations
- 6 features
- 97.6% legitimate cases
- 2.4% fraud cases

The dataset was split into training and testing sets using an 80:20 stratified split.

## What I explored

- Logistic Regression
- Confusion matrices
- Precision, Recall and F1-score
- Decision threshold tuning
- Class weighting
- Precision-Recall curve
- ROC curve and ROC-AUC
- Average Precision

## Experiments and results

The initial Logistic Regression model achieved 97.5% accuracy but detected zero fraudulent cases.

I then experimented with a lower decision threshold of 0.15.

| Metric | Result |
|---|---:|
| Accuracy | 97.25% |
| Precision | 40% |
| Recall | 20% |
| F1-score | 26.67% |

Next, I trained a class-weighted Logistic Regression model.

At a threshold of 0.60, the results were:

| Metric | Result |
|---|---:|
| Accuracy | 86% |
| Precision | 10.34% |
| Recall | 60% |
| F1-score | 17.65% |

Additional evaluation:
- ROC-AUC: 0.7413
- Average Precision: 0.1231

## Beyond accuracy

Fraud detection is not just about mathematical performance.

False negatives can result in missed fraudulent transactions and financial losses, while false positives can lead to genuine transactions being declined and customers being inconvenienced.

The best decision threshold therefore depends on the costs of these errors, not just the model's accuracy.

## Tools used

Python, NumPy, Pandas, Matplotlib and Scikit-learn.

## Future improvements

- Experiment with more classification algorithms.
- Explore additional techniques for handling class imbalance.
- Use larger, realistic datasets.
- Investigate threshold optimization using business costs.

## Takeaway

A high accuracy score does not necessarily mean a model is doing its job.

The goal is to build models that make useful predictions and solve the actual problem.

Note: This project uses synthetic data and is intended for learning and experimentation, not production use.
