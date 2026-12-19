import csv, io, os, re, time, collections
from pathlib import Path
from typing import Optional
import joblib
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import train
from storage import store

BASE = Path(__file__).parent
ADMIN = os.getenv("ADMIN_PASSWORD", "change-me")
app = FastAPI(title="SMS Spam Classifier")
if not (BASE / "model" / "model.joblib").exists():
    train.run()
MODEL = joblib.load(BASE / "model" / "model.joblib")
hits = collections.defaultdict(list)


def limit(req, n=40):
    ip = (req.headers.get("x-forwarded-for") or req.client.host).split(",")[0]
    now = time.time()
    hits[ip] = [t for t in hits[ip] if now - t < 60]
    if len(hits[ip]) >= n:
        raise HTTPException(429, "Too many requests, wait a minute.")
    hits[ip].append(now)


def mask(t):
    return re.sub(r"\+?\d[\d\s-]{7,}\d", "[PHONE]", t)


def lang(t):
    b = len(re.findall(r"[\u0980-\u09FF]", t))
    return "bn" if b > 0.3 * max(1, len(re.sub(r"\s", "", t))) else "en"


class Msg(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    client_id: str = Field(default="anon", max_length=64)


@app.post("/api/classify")
def classify(m: Msg, req: Request):
    limit(req)
    p = float(MODEL.predict_proba([m.text])[0][1])
    pred = "spam" if p >= 0.5 else "ham"
    store.add({
        "text": mask(m.text),
        "pred": pred,
        "prob": round(p, 4),
        "lang": lang(m.text),
        "client_id": m.client_id,
        "source": "classify",
    })
    return {"label": pred}


@app.get("/api/history")
def history(client_id: Optional[str] = None, limit_n: int = 12):
    limit_n = max(1, min(limit_n, 50))
    if client_id:
        rows = store.history(client_id, limit_n)
    else:
        rows = sorted(store.all(), key=lambda r: (r.get("ts", 0), r.get("id", 0)), reverse=True)[:limit_n]
    return [{k: r[k] for k in ["ts", "text", "pred"]} for r in rows]


@app.get("/api/stats")
def stats():
    rows = store.all()
    sp = sum(r["pred"] == "spam" for r in rows)
    return {"total": len(rows), "spam": sp, "safe": len(rows) - sp}


@app.get("/api/admin/export")
def export(x_admin_token: str = Header("")):
    if x_admin_token != ADMIN:
        raise HTTPException(401, "Wrong admin password")
    o = io.StringIO()
    w = csv.DictWriter(
        o,
        fieldnames=["id", "ts", "text", "pred", "prob", "lang", "client_id", "source"],
        extrasaction="ignore",
    )
    w.writeheader()
    w.writerows(store.all())
    return Response(
        "\ufeff" + o.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sms_data.csv"},
    )


@app.get("/admin")
def admin_page():
    return FileResponse(BASE / "static" / "admin.html")


app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")
