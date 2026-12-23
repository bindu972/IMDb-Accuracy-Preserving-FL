# IMDb Federated Learning + Machine Unlearning prototype

## Files
- `imdb_accuracy_fl.py`: training and unlearning prototype
- `requirements.txt`: Python dependencies
- `IMDB Dataset.csv`: add the Kaggle IMDb 50K CSV here

## CSV format
The CSV must contain `review` and `sentiment` columns. Sentiment values should be `positive` and `negative`.

## Windows setup
Open PowerShell in this folder:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Small smoke test
```powershell
python imdb_accuracy_fl.py --csv "IMDB Dataset.csv" --max-rows 2000 --clients 2 --rounds 1 --batch-size 4
```

The first run downloads the pretrained DistilBERT model and therefore needs internet access.
A GPU is recommended. CPU training can be slow.

## Research limitations
This is a local prototype. Federated clients are simulated on one computer. The audit ledger is a local hash chain, not a deployed blockchain. The unlearning baseline retrains from the pretrained model on retain-only data; it is not a formal proof of deletion. Accuracy is measured, not guaranteed, and the held-out test set is not used for tuning.
