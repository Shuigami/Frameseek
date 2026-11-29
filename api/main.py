"""API Frameseek : recherche, films, miniatures et vidéos, front compilé.

Lancer : uv run uvicorn main:app --app-dir api
"""

import json
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from frameseek.pipeline import DATA

INDEX = DATA / "index"
WEB = Path(__file__).parents[1] / "web" / "build"
METRICS = Path(__file__).parents[1] / "eval" / "results" / "summary.json"
METRICS_VPS = METRICS.with_name("vps.json")  # même évaluation, mesurée en production
FILM_ID = re.compile(r"^[0-9a-f]{16}$")
THUMB = re.compile(r"^\d{4}_\d\.jpg$")
SEARCH_PER_MINUTE = 30  # par IP : large pour un humain, coupe les scripts sur un VPS à 2 vCPU
_recent: dict[str, deque[float]] = defaultdict(deque)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "searcher"):  # les tests injectent le leur
        from frameseek.search import Searcher

        app.state.searcher = Searcher(INDEX)
        # charge les poids mappés en mémoire avant la première vraie requête (sinon ~2 s)
        try:
            app.state.searcher.search("warm up", 1)
        except Exception as e:  # Qdrant pas encore prêt : la première requête sera lente
            print(f"échauffement impossible : {e}")
    yield


app = FastAPI(title="Frameseek", lifespan=lifespan)


def _film_id(fid: str) -> str:
    if not FILM_ID.match(fid):
        raise HTTPException(404, "film inconnu")
    return fid


def _rate_limit(ip: str) -> None:
    now = time.monotonic()
    if len(_recent) > 10_000:  # shortcut: tout oublier plutôt que trier, suffit pour une démo
        _recent.clear()
    hits = _recent[ip]
    while hits and hits[0] <= now - 60:
        hits.popleft()
    if len(hits) >= SEARCH_PER_MINUTE:
        raise HTTPException(
            429, "Trop de recherches d'affilée : réessayez dans une minute.", {"Retry-After": "60"}
        )
    hits.append(now)


@lru_cache(maxsize=512)  # les requêtes d'exemple reviennent à chaque visite
def _search(q: str, limit: int, film: str | None) -> dict:
    return app.state.searcher.search(q, limit, film)


@app.get("/api/search")
def search(
    request: Request,
    q: str = Query(min_length=1, max_length=200),
    limit: int = Query(12, ge=1, le=48),
    film: str | None = None,
):
    q = q.strip()
    if not q:
        raise HTTPException(422, "requête vide")
    film = _film_id(film) if film else None
    _rate_limit(request.client.host if request.client else "?")
    return _search(q, limit, film)


@app.get("/api/films")
def films():
    keys = ("id", "title", "year", "license", "source", "duration")
    return [{k: m[k] for k in keys} for m in app.state.searcher.films.values()]


@app.get("/api/metrics")
def metrics():
    if not METRICS.is_file():
        raise HTTPException(404, "aucune évaluation : lancer `frameseek eval`")
    data = json.loads(METRICS.read_text(encoding="utf-8"))
    if METRICS_VPS.is_file():
        data["production"] = json.loads(METRICS_VPS.read_text(encoding="utf-8"))
    return data


@app.get("/thumbs/{fid}/{name}")
def thumb(fid: str, name: str):
    path = INDEX / _film_id(fid) / "thumbs" / name
    if not THUMB.match(name) or not path.is_file():
        raise HTTPException(404, "miniature inconnue")
    return FileResponse(path, headers={"Cache-Control": "public, max-age=86400"})


@app.get("/media/{fid}.mp4")
def media(fid: str):
    path = INDEX / _film_id(fid) / "video.mp4"
    if not path.is_file():
        raise HTTPException(404, "vidéo absente")
    return FileResponse(path, media_type="video/mp4")  # gère les requêtes Range (seek)


if WEB.is_dir():  # front compilé (npm run build dans web/)
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
