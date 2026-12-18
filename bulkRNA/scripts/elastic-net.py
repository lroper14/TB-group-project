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

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
import pickle
from joblib import dump
from pathlib import Path

ROOT = Path.cwd()

X_train = pd.read_csv(ROOT / "data-splits/X_train.csv")
X_test = pd.read_csv(ROOT / "data-splits/X_test.csv")
y_train = pd.read_csv(ROOT / "data-splits/y_train.csv").squeeze()
y_test = pd.read_csv(ROOT / "data-splits/y_test.csv").squeeze()

y_train.head()

# Set the elastic net feature selection
elastic_net = LogisticRegression(
    solver='saga',
    max_iter=10000,
    l1_ratio=0.5,
    random_state=42,
    verbose=1)

# Feature selection pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("feature_selector", SelectFromModel(elastic_net))
])

# Look at the keys so I know what to get in param_grid
for key in pipeline.get_params().keys():
    print(key)

param_grid = {'feature_selector__estimator__alpha': [1, 5, 10]}

search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="f1_macro",
    verbose=20,
    n_jobs=4)

import joblib
from joblib import parallel_config

feature_selector_file = Path("elastic-net-fs/elastic_net_feature_selector.pkl")

if feature_selector_file.exists():
    with open("elastic-net-fs/elastic_net_feature_selector.pkl", "rb") as file:
        selector = joblib.load(file)
else:
    # Run the grid search
    with parallel_config(max_nbytes=None):
        search.fit(X_train, y_train)

    # Get it's best parameters and best score
    best_params = search.best_params_
    best_score = search.best_score_

    print(f"The best parameters were {best_params} with a score of {best_score}")

    # Store the best feature selector
    best_feature_selector = search.best_estimator_

    # Read out that feature selector
    joblib.dump(best_feature_selector,
                "elastic-net-fs/elastic_net_feature_selector.pkl")

    # Store that best feature selector
    selector = best_feature_selector.named_steps["feature_selector"]


# Get the feature selector part of it
fs = selector.named_steps["feature_selector"]

selected_genes = X_train.columns[fs.get_support()]

selected_genes_df = pd.DataFrame(selected_genes, columns=["ensembl_id"])

selected_genes_df.to_csv("elastic-net-fs/selected_genes.csv")