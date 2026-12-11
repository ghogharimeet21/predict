import asyncio
import json
import sqlite3
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from tornado.websocket import websocket_connect
from tensorflow import keras
from engine import features, excursions, segments
from feed import BINANCE_HISTORICAL_URL
from utils import split_datetime


class Tracker:
    def __init__(self,run):
        self.symbol=json.loads((run/"metadata.json").read_text())["symbol"]
        self.model=keras.models.load_model(run/"model.keras")
        self.db=sqlite3.connect(run/"live.sqlite")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS forecasts(t INTEGER PRIMARY KEY, price REAL, up REAL, down REAL, a REAL, b REAL);
        CREATE TABLE IF NOT EXISTS candles(t INTEGER PRIMARY KEY,o REAL,h REAL,l REAL,c REAL,v REAL);
        """)
        self.rows=[]

    def candle(self,t,values,predict):
        if self.rows and t<=self.rows[-1][0]:
            return
        if self.rows and t-self.rows[-1][0]!=60000:
            self.rows=[]
        o,h,l,c,v=map(float,values)
        self.rows=(self.rows+[(t,o,h,l,c,v)])[-60:]
        with self.db:
            self.db.execute("insert or replace into candles values(?,?,?,?,?,?)",self.rows[-1])
            if len(self.rows)>=11:
                ref=self.rows[-11]
                future=self.rows[-10:]
                a,b=excursions(ref[4],max(r[2] for r in future),min(r[3] for r in future))
                self.db.execute("update forecasts set a=?,b=? where t=?",(a,b,ref[0]))
            if predict and len(self.rows)==60:
                data=pd.DataFrame([(*split_datetime(r[0]),*r[1:]) for r in self.rows],
                    columns=["date","time","open","high","low","close","volume"]).assign(symbol=self.symbol)
                if sum(len(s)==60 for s in segments(data)):
                    x=features(data)[20:]
                    if np.isfinite(x).all():
                        up,down=self.model(x[None],training=False).numpy()[0]
                        self.db.execute("insert or ignore into forecasts values(?,?,?,?,NULL,NULL)",
                                        (t,c,float(up),float(down)))

    def bootstrap(self):
        cutoff=int(time.time()//60)*60000
        pending=self.db.execute("select min(t) from forecasts where a is null").fetchone()[0]
        start=min(cutoff-61*60000,pending or cutoff)
        self.rows=[]
        while start<cutoff:
            resp=requests.get(BINANCE_HISTORICAL_URL,params=dict(symbol=self.symbol,interval="1m",
                startTime=start,endTime=cutoff-1,limit=1000),timeout=15)
            resp.raise_for_status()
            batch=resp.json()
            if not batch:
                break
            for r in batch:
                self.candle(r[0],r[1:6],False)
            start=batch[-1][0]+60000


async def stream(run=None):
    root=Path("artifacts")
    tracker=Tracker(run or root/(root/"current").read_text())
    while True:
        ws=None
        try:
            ws=await websocket_connect("wss://stream.binance.com:9443/ws/"+tracker.symbol.lower()+"@kline_1m",connect_timeout=15)
            tracker.bootstrap()
            while True:
                msg=await asyncio.wait_for(ws.read_message(),90)
                if msg is None:
                    raise ConnectionError("Stream closed")
                k=json.loads(msg)["k"]
                if k["x"]:
                    if tracker.rows and k["t"]>tracker.rows[-1][0]+60000:
                        raise ConnectionError("Missing minute, reconnecting")
                    tracker.candle(k["t"],[k[i] for i in "ohlcv"],True)
        except (OSError,TimeoutError,requests.RequestException,ConnectionError) as exc:
            print(exc,flush=True)
            await asyncio.sleep(5)
        finally:
            if ws:
                ws.close()


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path)
    asyncio.run(stream(parser.parse_args().run))
