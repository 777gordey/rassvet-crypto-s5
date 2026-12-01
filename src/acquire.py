import ctypes as C
import hashlib
import json
import os
import re
import shutil
import sqlite3
import statistics
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
ROOT = Path("D:/CRYPTO/fast_track")
MIRROR = Path("D:/CRYPTO/raw/binance")
RAW = ROOT / "raw"
DB = "file:D:/CRYPTO/history_h1/manifest.sqlite3?mode=ro"
COINS = "BTCUSDT ETHUSDT SOLUSDT 1000BONKUSDT 1000PEPEUSDT DOGEUSDT ENAUSDT ORDIUSDT TRXUSDT WIFUSDT WLDUSDT XRPUSDT ZECUSDT".split()
CDN = "https://data.binance.vision/"
BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/"
FLOOR = 170 * 1024**3
def log(event, **kw):
    with (ROOT/"acquisition.jsonl").open("a",encoding="utf-8") as f:
        print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),event=event,**kw)),file=f)
def gate(label):
    pdh=C.WinDLL("pdh")
    class Value(C.Structure):
        _fields_=[("status",C.c_uint32),("value",C.c_double)]
    for attempt in range(31):
        q=C.c_void_p()
        if pdh.PdhOpenQueryW(None,0,C.byref(q)): raise RuntimeError("PDH open")
        counters=[]
        try:
            for metric in ("% Idle Time","Avg. Disk Queue Length"):
                c=C.c_void_p()
                rc=pdh.PdhAddEnglishCounterW(q,"\\LogicalDisk(D:)\\"+metric,0,C.byref(c))
                if rc: raise RuntimeError(f"PDH add {rc}")
                counters.append(c)
            if pdh.PdhCollectQueryData(q): raise RuntimeError("PDH baseline")
            time.sleep(30)
            if pdh.PdhCollectQueryData(q): raise RuntimeError("PDH sample")
            values=[]
            for c in counters:
                v=Value()
                rc=pdh.PdhGetFormattedCounterValue(c,0x200,None,C.byref(v))
                if rc or v.status>1: raise RuntimeError(f"PDH read {rc}/{v.status}")
                values.append(v.value)
        finally: pdh.PdhCloseQuery(q)
        busy=100-values[0]; queue=values[1]
        wait=(busy>90 or queue>4) and attempt<30
        log("disk_sample",label=label,busy=busy,queue=queue,wait=wait)
        if not wait:return
        time.sleep(60)
def state(key):
    with sqlite3.connect(DB,uri=True,timeout=4) as db:
        return db.execute("select state,sha256 from manifest where key=?",(key,)).fetchone()
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def allowed(key):
    s=key.split("/")
    if len(s)<7 or s[:3]!=["data","futures","um"] or s[5] not in COINS:return False
    name=s[-1]
    if s[4]=="klines" and len(s)==8 and s[6]=="1m":tag="1m"
    elif s[4]=="fundingRate" and len(s)==7 and s[3]=="monthly":tag="fundingRate"
    else:return False
    prefix=s[5]+"-"+tag+"-"
    if not name.startswith(prefix) or not name.endswith(".zip"):return False
    period=name[len(prefix):-4]
    return ((s[3]=="monthly" and re.fullmatch(r"\d{4}-\d{2}",period) and period<="2025-10") or
            (s[3]=="daily" and re.fullmatch(r"2025-11-(0[1-9]|1[0-4])",period)))
def get(key):
    if not allowed(key):raise ValueError("period gate")
    deadline=time.monotonic()+1800
    while True:
        row=state(key)
        mirror=MIRROR/key
        if row and row[0]=="downloading":
            if time.monotonic()>=deadline:log("D_h1_timeout",key=key);return
            log("wait_h1",key=key);time.sleep(30);continue
        if row and row[0]=="verified" and mirror.is_file() and digest(mirror)==row[1]:
            return str(mirror),row[1]
        break
    target=RAW/key
    for attempt in range(5):
        try:
            url=(CDN if attempt%2==0 else BUCKET)+key
            with urllib.request.urlopen(url+".CHECKSUM",timeout=20) as f:
                fields=f.read(2048).decode().split()
            if not re.fullmatch("[a-fA-F0-9]{64}",fields[0]) or fields[1].lstrip("*")!=target.name:raise ValueError("checksum format")
            expected=fields[0].lower()
            for p in (mirror,target,*target.parent.glob(target.name+".try*")):
                if p.is_file() and digest(p)==expected:return str(p),expected
            row=state(key)
            if row and row[0] in ("downloading","verified"):return get_after_refresh(key,row)
            if shutil.disk_usage(ROOT).free<=FLOOR:raise SystemExit("disk floor")
            with urllib.request.urlopen(url,timeout=50) as f:
                size=int(f.headers["Content-Length"])
                if shutil.disk_usage(ROOT).free-size<FLOOR:raise SystemExit("projected disk floor")
                target.parent.mkdir(parents=True,exist_ok=True)
                dest=target if not target.exists() else target.with_name(target.name+".try"+str(time.time_ns()))
                h=hashlib.sha256()
                with dest.open("xb") as out:
                    while chunk:=f.read(512*1024):
                        if shutil.disk_usage(ROOT).free-len(chunk)<FLOOR:raise SystemExit("shared disk floor")
                        out.write(chunk);h.update(chunk)
            if dest.stat().st_size!=size or h.hexdigest()!=expected:raise ValueError("size/hash")
            return str(dest),expected
        except (OSError,ValueError,IndexError) as exc:
            log("transfer_error",key=key,attempt=attempt+1,error=str(exc))
            if isinstance(exc,urllib.error.HTTPError) and exc.code==404 and attempt>=1:break
            time.sleep(2)
    log("D_unavailable",key=key)
def get_after_refresh(key,row):
    if row[0]=="verified":
        p=MIRROR/key
        if p.is_file() and digest(p)==row[1]:return str(p),row[1]
        log("D_h1_verified_file_mismatch",key=key);return None
    return get(key)
def first_month(prefix):
    errors=[]
    for attempt in range(5):
        try:
            url=BUCKET+"?"+urlencode({"prefix":prefix,"max-keys":1})
            with urllib.request.urlopen(url,timeout=20) as f:doc=ET.parse(f)
            key=doc.findtext(".//{*}Contents/{*}Key")
            if key and allowed(key):return key[-11:-4]
            raise ValueError("No pre-SAFE monthly start")
        except (OSError,ValueError) as exc:errors.append(str(exc))
    log("listing_error",prefix=prefix,errors=errors)
def run():
    for coin in COINS:
        start=time.monotonic()
        gate("download "+coin)
        for dataset,tag in [("klines","1m"),("fundingRate","fundingRate")]:
            path=f"{dataset}/{coin}/"+("1m/" if tag=="1m" else "")
            prefix="data/futures/um/monthly/"+path+coin+"-"+tag+"-"
            first=first_month(prefix)
            if not first:
                # Finite historical upper bound for USD-M. Archive responses determine coverage.
                first="2019-09"
            y,m=map(int,first.split("-"))
            periods=[]
            while (y,m)<=(2025,10):
                periods.append(prefix+f"{y:04}-{m:02}.zip")
                y,m=(y+1,1) if m==12 else (y,m+1)
            if tag=="1m":
                periods += [prefix.replace("/monthly/","/daily/")+f"2025-11-{d:02}.zip" for d in range(1,15)]
            for key in periods:
                result=get(key)
                if result:log("verified",key=key,path=result[0],sha256=result[1])
        log("coin_finished",coin=coin,elapsed=time.monotonic()-start)
if __name__=="__main__":
    if not C.windll.kernel32.SetPriorityClass(C.c_void_p(-1),0x4000):raise OSError("BelowNormal")
    run()

