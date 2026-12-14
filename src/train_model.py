"""Run the corrected benchmark and emit a small reproducible report."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.model import fit_model, host_split, median_predictions

ROOM_TYPES = ["Casa/Apartamento inteiro", "Quarto privado"]


def errors(y, pred):
    return {"mae_brl": round(mean_absolute_error(y, pred), 2),
            "rmse_brl": round(float(np.sqrt(mean_squared_error(y, pred))), 2)}


def run_training(df, destination, *, plots=False, source):
    with Path(source).open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {
        "source_sha256": checksum, "eligible_listings": len(df),
        "median_eligible_brl": round(float(df["preco_brl"].median()), 2),
        "target": "advertised nightly price in BRL",
        "holdout": "20% of hosts within each room type, random_state=42",
        "versions": {"pandas": pd.__version__, "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "xgboost": xgboost.__version__},
        "room_types": {},
    }
    for room_type in ROOM_TYPES:
        frame = df.loc[df["room_type"] == room_type]
        if len(frame) < 50 or frame["host_id"].nunique() < 2:
            raise ValueError(f"Not enough listings or hosts for evaluation: {room_type}")
        train, test = host_split(frame)
        pred = fit_model(train).predict(test)
        y = test["preco_brl"]
        report["room_types"][room_type] = {
            "train_listings": len(train), "test_listings": len(test),
            "train_hosts": train["host_id"].nunique(), "test_hosts": test["host_id"].nunique(),
            "median_baseline": errors(y, median_predictions(train, test)),
            "xgboost": errors(y, pred),
        }
        if plots:
            from src.model_visualization import grafico_real_vs_previsto, distribuicao_erro
            suffix = "imovel_inteiro" if room_type == ROOM_TYPES[0] else "quarto_privado"
            grafico_real_vs_previsto(y, pred, suffix)
            distribuicao_erro(y, pred, suffix)
    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    output.write_text(rendered, encoding="utf-8")
    print(rendered)
    return report
