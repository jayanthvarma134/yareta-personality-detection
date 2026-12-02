# yareta-personality-detection

A personality detection model for Yareta



## Create the data splits

The split script copies the root `essays.csv` byte-for-byte into `data\essays.csv`, then creates deterministic, iterative multilabel-stratified train, validation and test CSVs. It also writes `data\split_manifest.json` with the seed, dataset hash, split IDs and label counts.

Install the requirements and run from the repository root:

```powershell
python -m pip install -r requirements.txt
python data\create_splits.py
```

The root `essays.csv` is left unchanged. Split CSVs retain all source columns, including `#AUTHID` for tracing examples; do not use that ID as a model feature.

