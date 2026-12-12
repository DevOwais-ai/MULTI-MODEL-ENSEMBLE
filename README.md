# Multi-Model Ensemble for Noisy Data Classification

**Course project:** Machine Learning\
**Student ID:** 24f-AI-071\
**Dataset:** Titanic passenger survival dataset\
**Target:** `Survived` (`0` = did not survive, `1` = survived)

## Project Overview

This project builds and compares several supervised machine-learning
classifiers for Titanic survival prediction. It includes data cleaning,
feature engineering, preprocessing, feature selection, cross-validation,
a Bagging ensemble, and final evaluation on a held-out test set.

The models implemented are:

-   Decision Tree
-   Gaussian Naïve Bayes
-   Support Vector Machine (SVM) with an RBF kernel
-   Bagging ensemble of Decision Trees

## Repository Contents

  ----------------------------------------------------------------------------
  File                                     Description
  ---------------------------------------- -----------------------------------
  `ML_Assignment_24f-AI-071.ipynb`         Main Jupyter Notebook containing
                                           the complete implementation and
                                           evaluation

  `ML_Assignment_24f-AI-071_Report.docx`   Assignment report describing the
                                           methodology and analysis

  `README.md`                              Project overview and instructions
  ----------------------------------------------------------------------------

> Keep the filenames in this table consistent with the files you upload.
> If you rename a file, update this table accordingly.

## Dataset

The notebook loads the Titanic CSV directly from this public GitHub
dataset:

`https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv`

An internet connection is required when running the notebook for the
first time. The dataset includes passenger information and the
`Survived` target column.

## Methodology

### 1. Data preparation and feature engineering

-   Removes `PassengerId`, `Name`, `Ticket`, and `Cabin`.
-   Creates `FamilySize` using `SibSp + Parch + 1`.
-   Removes duplicate records and rows with a missing target.
-   Separates the predictors from the `Survived` target.

### 2. Preprocessing

Preprocessing is implemented with scikit-learn pipelines:

-   Numerical missing values: median imputation.
-   Numerical scaling: `RobustScaler`.
-   Categorical missing values: most-frequent imputation.
-   Categorical encoding: one-hot encoding with unknown categories
    ignored.
-   Feature selection: `SelectPercentile` using mutual information,
    retaining 80% of transformed features.

The preprocessing steps are fitted within the pipeline during
cross-validation to reduce data leakage.

### 3. Model training

-   **Decision Tree:** maximum depth 5, minimum split size 10, minimum
    leaf size 5.
-   **Gaussian Naïve Bayes:** probabilistic classification baseline.
-   **SVM:** RBF kernel, `C=1.0`, and `gamma="scale"`.

The data is divided into training and test sets using an 80/20 split,
stratified by the target class.

### 4. Ensemble learning

A Bagging classifier is built from 100 Decision Trees. Each estimator is
trained using a bootstrap sample, with `max_samples=0.8`. The base trees
use a maximum depth of 5 and a minimum leaf size of 5.

### 5. Evaluation

The notebook uses stratified 5-fold cross-validation on the training
data and evaluates the fitted models on the held-out test set. It
reports:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   Classification reports
-   Confusion matrices
-   Training-versus-test accuracy comparison as an overfitting check

Actual scores are generated when the notebook is executed. They are
intentionally not hard-coded in this README because results should come
from the current notebook run.

## How to Run

### Option A: Google Colab

1.  Download or clone this repository.
2.  Open [Google Colab](https://colab.research.google.com/).
3.  Upload `ML_Assignment_24f-AI-071.ipynb`.
4.  Select **Runtime → Run all**.
5.  Wait for the dataset to load and all cells to finish.
6.  Review the cross-validation table, test-set metrics, confusion
    matrices, and overfitting comparison.
7.  Save the executed notebook with its outputs.

### Option B: Run locally

Python 3.9 or later is recommended.

Install the required packages:

``` bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Start Jupyter:

``` bash
jupyter notebook
```

Open `ML_Assignment_24f-AI-071.ipynb` and run all cells from top to
bottom.

## Notes and Limitations

-   The notebook requires internet access to download the dataset from
    the public URL.
-   Results may vary if the dataset, package versions, or model settings
    change.
-   The project uses a fixed random seed (`42`) for reproducibility.
-   Bagging is not guaranteed to outperform an individual classifier.
    The best model should be selected using the measured evaluation
    results, especially the F1-score and confusion matrix.
-   The report should be updated with the final metrics after running
    the current notebook from a fresh kernel.

## Author

**Student ID:** 24f-AI-071\
**Project:** Multi-Model Ensemble for Noisy Data Classification
