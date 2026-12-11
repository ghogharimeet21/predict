"""Replay real candles and compare persisted forecasts against independent labels."""
import json
import sqlite3
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from engine import samples
from live import Tracker

root=Path("artifacts")
run=root/(root/"current").read_text()
symbol=json.loads((run/"metadata.json").read_text())["symbol"]
rows=pd.read_feather("dataset.feather").query("symbol == @symbol").tail(90).reset_index(drop=True)
x,y=samples(rows)
with tempfile.TemporaryDirectory() as directory:
    tmp=Path(directory)
    for name in ["model.keras","metadata.json"]:
        (tmp/name).symlink_to((run/name).resolve())
    tracker=Tracker(tmp)
    for row in rows.itertuples():
        ts=int(pd.Timestamp(str(row.date),tz="UTC").timestamp()+row.time)*1000
        tracker.candle(ts,[row.open,row.high,row.low,row.close,row.volume],True)
    scored=np.array(tracker.db.execute("select up,down,a,b from forecasts where a is not null order by t").fetchall())
    np.testing.assert_allclose(scored[:,:2],tracker.model(x).numpy(),atol=1e-5)
    np.testing.assert_allclose(scored[:,2:],y)
    for i,(a,b) in enumerate(y):
        future=rows.iloc[i+60:i+70]
        ref=rows.close.iloc[i+59]
        np.testing.assert_allclose([a,b],[100*max(0,(future.high.max()-ref)/ref),
                                        100*max(0,(ref-future.low.min())/ref)])
    assert tracker.db.execute("select count(*) from forecasts where a is null").fetchone()[0]==10
    print(f"Verified {len(y)} forecasts and ten pending horizons.")
