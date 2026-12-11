import asyncio
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tornado.web import Application, RequestHandler, HTTPError
from engine import metrics

root=Path("artifacts")
jobs={}
live_run=None


class Panel(RequestHandler):
    def get(self,action):
        if not action:
            self.set_header("Content-Type","text/html")
            self.finish(Path("dashboard.html").read_text())
            return
        threshold=float(self.get_argument("threshold","0.25"))
        state={"jobs":{k:v.poll() for k,v in jobs.items()}}
        if (root/"progress.csv").exists() and (root/"progress.csv").stat().st_size:
            state["progress"]=pd.read_csv(root/"progress.csv").to_dict("records")
        if (root/"current").exists():
            run=root/(root/"current").read_text()
            state["symbol"]=json.loads((run/"metadata.json").read_text())["symbol"]
            with np.load(run/"evaluation.npz") as data:
                y,p=data["actual"],data["predicted"]
                state["test"]=metrics(y,p,threshold)
                state["baseline"]=metrics(y,np.broadcast_to(data["baseline"],y.shape),threshold)
                state["series"]=np.column_stack([y,p])[-200:].tolist()
            state["historical_run"]=run.name
            run=live_run or run
            state["live_run"]=run.name
            state["live_symbol"]=json.loads((run/"metadata.json").read_text())["symbol"]
            if (run/"live.sqlite").exists():
                with sqlite3.connect(run/"live.sqlite") as db:
                    state["candles"]=db.execute("select * from candles order by t desc limit 90").fetchall()[::-1]
                    state["latest"]=db.execute("select * from forecasts order by t desc limit 1").fetchone()
                    state["recent"]=db.execute("select * from forecasts order by t desc limit 30").fetchall()
                    scored=np.array(db.execute("select a,b,up,down from forecasts where a is not null").fetchall())
                    state["scored"]=len(scored)
                    if len(scored):
                        state["live"]=metrics(scored[:,:2],scored[:,2:],threshold)
        self.write(state)

    def post(self,action):
        global live_run
        if self.request.headers.get("Origin")!="http://"+self.request.host:
            raise HTTPError(403)
        job=self.get_argument("job")
        if job not in ("train","live"):
            raise HTTPError(400)
        proc=jobs.get(job)
        if action=="stop" and proc and proc.poll() is None:
            proc.terminate()
        if action=="start" and (not proc or proc.poll() is not None):
            if job=="live" and not (root/"current").exists():
                raise HTTPError(409,reason="Train a model first")
            command=[sys.executable,job+".py"]
            if job=="live":
                live_run=root/(root/"current").read_text()
                command.extend(["--run",str(live_run)])
            jobs[job]=subprocess.Popen(command)
        self.finish()


async def main():
    Application([(r"/(.*)",Panel)]).listen(8765,address=os.environ.get("DASHBOARD_HOST","127.0.0.1"))
    try:
        await asyncio.Event().wait()
    finally:
        for p in jobs.values():
            if p.poll() is None:
                p.terminate()


if __name__=="__main__":
    asyncio.run(main())
