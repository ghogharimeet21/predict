import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from feed import get_data
from engine import samples, FEATURES
from models import build, keras


def train(args):
    keras.utils.set_random_seed(42)
    data = (get_data(args.symbol,args.start,args.end) if args.start else pd.read_feather(args.file))
    data = data[data.symbol==args.symbol].sort_values(["date","time"]).tail(args.rows)
    if data.duplicated(["date","time"]).any():
        raise ValueError("Duplicate candle timestamp in training data")
    n = len(data)
    splits = [samples(data.iloc[a:b]) for a,b in [(0,7*n//10),(7*n//10,85*n//100),(85*n//100,n)]]
    (x,y), validation, (test,actual) = splits
    model = build(x.mean(axis=(0,1)),x.var(axis=(0,1)))
    root = Path(args.out)
    root.mkdir(exist_ok=True,parents=True)
    history = model.fit(x,y,validation_data=validation,epochs=args.epochs,batch_size=128,
        callbacks=[keras.callbacks.CSVLogger(root/"progress.csv"),
                   keras.callbacks.EarlyStopping(patience=4,restore_best_weights=True)],verbose=2)
    prediction = model.predict(test,verbose=0)
    run = Path(tempfile.mkdtemp(prefix="run-",dir=root))
    model.save(run/"model.keras")
    np.savez(run/"evaluation.npz",actual=actual,predicted=prediction,baseline=y.mean(axis=0))
    (run/"metadata.json").write_text(json.dumps(dict(symbol=args.symbol,features=FEATURES,history=history.history)))
    (root/"current.tmp").write_text(run.name)
    (root/"current.tmp").replace(root/"current")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--file",default="dataset.feather")
    p.add_argument("--symbol",default="BTCUSDT")
    p.add_argument("--start",type=int)
    p.add_argument("--end",type=int)
    p.add_argument("--rows",type=int,default=30000)
    p.add_argument("--epochs",type=int,default=15)
    p.add_argument("--out",default="artifacts")
    args=p.parse_args()
    if bool(args.start)!=bool(args.end):
        p.error("Supply both UTC dates")
    train(args)
