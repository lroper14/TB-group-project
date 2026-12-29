# Code for working in BlueBEAR (UoB HPC)
# Set of commands to run every time to work from the virtual environment

import os
from pathlib import Path
import sys
import site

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

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from joblib import parallel_config
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, GridSearchCV
from scipy.stats import randint
import pandas as pd
import os

def rf_random_search(X_train, y_train, X_test,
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

    rf = RandomForestClassifier(random_state=42,
                                n_estimators=500,
                                n_jobs=n_jobs, verbose=1)

    param_grid = {
        "classifier__max_features": ['sqrt', 'log2', 0.05, 0.1, 0.25, 0.5, None],
        "classifier__max_depth": [None, 1, 3, 5, 10],
        "classifier__min_samples_leaf": randint(1,5),
        "classifier__min_samples_split": randint(2, 20),
        "classifier__class_weight": [None, 'balanced'],
        "classifier__n_estimators": [100, 300, 500, 750, 1000]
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

    cv = StratifiedKFold(n_splits=5,
                         shuffle=True,
                         random_state=42)

    pipeline = Pipeline([
        ("scaler", scaler),
        ("feature_selector", SelectFromModel(elastic_net)),
        ("classifier", rf)
    ], verbose=True)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        scoring=scoring,
        cv=cv,
        refit=refit_metric,
        random_state=42,
        n_jobs=n_jobs,
        n_iter=n_iter,
        verbose=3
    )

    print("Running Random Forest Randomised search...")
    with parallel_config(max_nbytes=None):

        print(f"Randomised search verbosity: {search.verbose}", flush=True)
        print(f"Number of workers: {search.n_jobs}", flush=True)
        search.fit(X_train, y_train)

    print("Best params:")
    print(search.best_params_)
    print()
    print("Best score:")
    print(search.best_score_)

    results = pd.DataFrame(search.cv_results_)

    print(results[['params', 'mean_fit_time', 'std_fit_time']])

    y_pred = search.predict(X_test)
    best_model = search.best_estimator_

    return best_model, y_pred

def rf_grid_search(X_train, y_train, X_test):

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

    rf = RandomForestClassifier(random_state=42,
                                n_estimators=500,
                                n_jobs=n_jobs, verbose=1)

    param_grid = {
        "classifier__max_features": ['sqrt', 'log2', 0.05, 0.1, 0.25, 0.5, None],
        "classifier__max_depth": [None, 1, 3, 5, 10],
        "classifier__min_samples_leaf": randint(1,5),
        "classifier__min_samples_split": randint(2, 20),
        "classifier__class_weight": [None, 'balanced'],
        "classifier__n_estimators": [100, 300, 500, 750, 1000]
    }

    cv = StratifiedKFold(n_splits=5,
                         shuffle=True,
                         random_state=42)

    pipeline = Pipeline([
        ("scaler", scaler),
        ("feature_selector", SelectFromModel(elastic_net)),
        ("classifier", rf)
    ], verbose=True)

    search = GridSearchCV(estimator=pipeline,
                       param_grid=param_grid,
                       scoring='roc_auc_ovr',
                       cv=cv,
                       random_state=42,
                       n_jobs=n_jobs,
                       verbose=3)

    print("Running Random Forest Grid search...")

    with parallel_config(max_nbytes=None):

        print(f"Randomised search verbosity: {search.verbose}", flush=True)
        print(f"Number of workers: {search.n_jobs}", flush=True)
        search.fit(X_train, y_train)

    print("Best params:")
    print(search.best_params_)
    print()
    print("Best score:")
    print(search.best_score_)

    results = pd.DataFrame(search.cv_results_)

    print(results[['params', 'mean_fit_time', 'std_fit_time']])

    y_pred = search.predict(X_test)
    best_model = search.best_estimator_

    return best_model, y_pred


