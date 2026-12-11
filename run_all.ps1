# Reproduces the headline model (v5nopay). Run from the project root in PowerShell, one step at a time if you prefer.
$ErrorActionPreference = "Stop"
python src/prepare.py --raw data/raw/HI-Small_Trans.csv
python src/features.py
python tests/test_no_future.py 1000000
python src/train_eval.py --iters 700 --drop dow hour payment_format --bootstrap 100 --tag v5nopay
python src/error_analysis.py --tag v5nopay
python src/explain.py --tag v5nopay
# Replace the two numbers with the account-level fractions printed by error_analysis.py
python src/make_model_card.py --tag v5nopay --account-recall 0.513 --account-precision 0.723
python dashboard/build_console.py
