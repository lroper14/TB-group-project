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

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel


# See if I can upload the feature selector and check the hyperparameters
feature_selector_file = Path(ROOT / "elastic-net-fs/elastic_net_feature_selector.pkl")
# If the elastic-net.py script is run, then it should output the feature selector, but it told me that the best
# hyperparameters were alpha=1
if feature_selector_file.exists():

    feature_selector = joblib.load(feature_selector_file)

    print(feature_selector.get_params())

def logistic_regression(X_train,y_train, X_test):



    # Set the scaler
    scaler = StandardScaler()

    # Set the elastic net feature selection
    elastic_net = LogisticRegression(
        solver='saga',
        max_iter=10000,
        l1_ratio=0.5,
        alpha=1,
        random_state=42,
        verbose=1)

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
        ("classifier"), logistic_regression
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(scaler.transform(X_test))

    return y_pred