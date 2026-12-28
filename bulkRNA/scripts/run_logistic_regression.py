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
sys.path.append(str(ROOT))
print(ROOT)
MODELS = Path(ROOT / "models/")
os.chdir(ROOT)

from model_scripts.logistic_regression import (logistic_regression,
                                               logistic_regression_grid_search, logistic_regression_random_search)
import pandas as pd
import joblib

# Import the training and X_test files
X_train = pd.read_csv(ROOT / "data-splits/X_train.csv")
X_test = pd.read_csv(ROOT / "data-splits/X_test.csv")
y_train = pd.read_csv(ROOT / "data-splits/y_train.csv").squeeze()

logistic_regression_file = Path(ROOT / "models/logistic_regression_plain.pkl")
if not logistic_regression_file.exists():
    # Get y predictions from the normal logistic regression without grid search
    pipeline, y_pred = logistic_regression(X_train=X_train,
                                                     y_train=y_train,
                                                     X_test=X_test)

    # Dump the logistic regression model
    joblib.dump(pipeline, MODELS / "logistic_regression_plain.pkl")

    # Save this to a csv
    pd.DataFrame({
        'y_pred': y_pred
    }).to_csv(MODELS / "model_predictions/y_pred_lg_plain.csv", index=False)

logistic_regression_file = Path(ROOT / "models/logistic_regression_best.pkl")
if not logistic_regression_file.exists():
    # Get the best model and y_pred from grid search
    best_model, y_pred = logistic_regression_random_search(X_train=X_train, y_train=y_train, X_test=X_test)

    # Dump the logistic regression model
    joblib.dump(best_model, MODELS / "logistic_regression_best.pkl")

    # Save y_pred to a data frame
    pd.DataFrame({
        'y_pred': y_pred
    }).to_csv(MODELS / "model_predictions/y_pred_lg_grid_search.csv", index=False)



