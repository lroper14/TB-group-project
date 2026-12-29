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
import argparse

# Import the training and X_test files
X_train = pd.read_csv(ROOT / "data-splits/X_train.csv")
X_test = pd.read_csv(ROOT / "data-splits/X_test.csv")
y_train = pd.read_csv(ROOT / "data-splits/y_train.csv").squeeze()

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--n_iter",
                        type=int,
                        default=10)
    # Argument to delete previous file
    parser.add_argument("--remove_file",
                        action="store_true",
                        help="Remove previous model in filepath")
    # Argument to determine search mode
    parser.add_argument("--search_mode",
                        type=str,
                        required=True,
                        choices=["random", "grid", "plain"])
    parser.add_argument("--refit_metric",
                        type=str,
                        required=True)


    args = parser.parse_args()

    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "model_predictions").mkdir(parents=True, exist_ok=True)

    lg_file = Path(ROOT / f"models/lg_{args.search_mode}_{args.refit_metric}.pkl")

    if args.remove_file:
        if lg_file.exists():
            # Remove files if user passed the argument
            print("Removing existing files...")
            os.remove(lg_file)
            os.remove(ROOT / f"models/model_predictions/y_pred_lg_{args.search_mode}_{args.refit_metric}.csv")
        else:
            print("No files to be removed")

    if not lg_file.exists():
        # Get y predictions from the normal logistic regression without grid search
        if args.search_mode == "plain":
            pipeline, y_pred = logistic_regression(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test)

        elif args.search_mode == "grid":
            pipeline, y_pred = logistic_regression_grid_search(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test
            )
        elif args.search_mode == "random":
            pipeline, y_pred = logistic_regression_random_search(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                n_iter=args.n_iter,
                refit_metric=args.refit_metric
            )
        else:
            raise ValueError(f"Unknown search mode: {args.search_mode}")

        # Dump the logistic regression model
        joblib.dump(pipeline, MODELS / f"lg_{args.search_mode}_{args.refit_metric}.pkl")

        # Save y_pred to a data frame
        pd.DataFrame({
            'y_pred': y_pred
        }).to_csv(MODELS / f"model_predictions/y_pred_lg_{args.search_mode}_{args.refit_metric}.csv", index=False)



