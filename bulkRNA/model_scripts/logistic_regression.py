# Code for working in BlueBEAR (UoB HPC)
# Set of commands to run every time to work from the virtual environment

import os
from pathlib import Path
import sys
import site

import pandas as pd

node_type = os.getenv('BB_CPU')
venv_dir = f'/rds/homes/l/lxr639/lewis-code/my-virtual-env'  # edit this line to match the venv directory format
venv_site_pkgs = Path(venv_dir) / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'site-packages'
if venv_site_pkgs.exists():
    site.addsitedir(str(venv_site_pkgs))
else:
    print(f"Path '{venv_site_pkgs}' not found. Check that it exists and/or that it exists for node-type '{node_type}'.")

# Basically stores the filepath for the virtual environment packages
venv_site_pkgs = "/rds/projects/b/bravol-tuberculosis/lewis-code/my-virtual-env/lib/python3.12/site-packages"
# Then sets this path as the first file path to go through when importing packages
sys.path.insert(0, venv_site_pkgs)

# Set the root path
ROOT = Path(__file__).resolve().parent.parent

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from joblib import parallel_config
from sklearn.model_selection import StratifiedKFold, GridSearchCV, RandomizedSearchCV

# See if I can upload the feature selector and check the hyperparameters
feature_selector_file = Path(ROOT / "elastic-net-fs/elastic_net_feature_selector.pkl")

def logistic_regression(X_train,
                        y_train,
                        X_test):

    # Set the scaler
    scaler = StandardScaler()

    # Set the elastic net feature selection
    elastic_net = LogisticRegression(
        solver='saga',
        max_iter=10000,
        l1_ratio=0.5,
        alpha=1,
        random_state=42)

    logistic_regression = LogisticRegression(
        l1_ratio=0.5,
        alpha=1,
        solver='newton-cd',
        max_iter=10000,
        random_state=42
    )

    # Feature selection pipeline
    pipeline = Pipeline([
        ("scaler", scaler),
        ("feature_selector", SelectFromModel(elastic_net)),
        ("classifier", logistic_regression)
    ], verbose=True)

    with parallel_config(max_nbytes=None):
        pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    return pipeline, y_pred


def logistic_regression_grid_search(X_train,
                        y_train,
                        X_test):
    # Set the scaler
    scaler = StandardScaler()

    # Set the elastic net feature selection
    elastic_net = LogisticRegression(
        solver='saga',
        max_iter=10000,
        l1_ratio=0.5,
        alpha=1,
        random_state=42)

    logistic_regression = LogisticRegression(
        max_iter=10000,
        random_state=42
    )

    cv = StratifiedKFold(n_splits=5,
                         shuffle=True,
                         random_state=42)

    param_grid = {
        "classifier__alpha": [0.001, 0.01, 0.1, 1, 10, 100],
        "classifier__l1_ratio": [0, 0.25, 0.5, 0.75, 1],
        "classifier__class_weight": [None, 'balanced'],
        "classifier__solver": ['saga', 'newton-cd', 'newton-cd-gram']
    }

    # Feature selection pipeline
    pipeline = Pipeline([
        ("scaler", scaler),
        ("feature_selector", SelectFromModel(elastic_net)),
        ("classifier", logistic_regression)
    ], verbose=True)

    grid_search = GridSearchCV(estimator=pipeline,
                               param_grid=param_grid,
                               cv=cv,
                               scoring='accuracy',
                               n_jobs=4,
                               verbose=3)

    print("Running logistic regression grid search...")
    with parallel_config(max_nbytes=None):
        grid_search.fit(X_train, y_train)

    print("Best params:")
    print(grid_search.best_params_)
    print()
    print("Best score:")
    print(grid_search.best_score_)

    y_pred = pipeline.predict(X_test)
    best_model = grid_search.best_estimator_

    return best_model, y_pred

def logistic_regression_random_search(X_train,
                        y_train,
                        X_test,
                        n_iter=10,
                        refit_metric='accuracy'):

    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

    # Set the scaler
    scaler = StandardScaler()

    # Set the elastic net feature selection
    elastic_net = LogisticRegression(
        solver='saga',
        max_iter=10000,
        l1_ratio=0.5,
        alpha=1,
        random_state=42)

    logistic_regression = LogisticRegression(
        max_iter=10000,
        random_state=42
    )

    cv = StratifiedKFold(n_splits=5,
                         shuffle=True,
                         random_state=42)

    param_grid = {
        "classifier__alpha": [0.001, 0.01, 0.1, 1, 10, 100],
        "classifier__l1_ratio": [0, 0.25, 0.5, 0.75, 1],
        "classifier__class_weight": [None, 'balanced'],
        "classifier__solver": ['saga', 'newton-cd', 'newton-cd-gram']
    }

    scoring = {
        "f1_macro": "f1_macro",
        "balanced_accuracy": "balanced_accuracy",
        "roc_auc": "roc_auc_ovo",
        "mcc": "matthews_corrcoef",
        "accuracy": "accuracy",
        "f1_weighted": "f1_weighted",
        "neg_log_loss": "neg_log_loss"
    }

    # Feature selection pipeline
    pipeline = Pipeline([
        ("scaler", scaler),
        ("feature_selector", SelectFromModel(elastic_net)),
        ("classifier", logistic_regression)
    ], verbose=True)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        cv=cv,
        scoring=scoring,
        refit=refit_metric,
        n_jobs=n_jobs,
        verbose=3,
        n_iter=n_iter,
        random_state=42
    )

    print("Running logistic regression randomised search...")
    with parallel_config(max_nbytes=None):
        search.fit(X_train, y_train)

    print("Best params:")
    print(search.best_params_)
    print()
    print("Best score:")
    print(search.best_score_)

    y_pred = pipeline.predict(X_test)
    best_model = search.best_estimator_

    results = pd.DataFrame(search.cv_results_)

    print(results[['params', 'mean_fit_time', 'std_fit_time']])

    return best_model, y_pred