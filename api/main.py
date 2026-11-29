"""API Frameseek : recherche, films, miniatures et vidéos (en local ; Caddy les servira en prod).

Lancer : uv run uvicorn main:app --app-dir api
"""

import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from frameseek.pipeline import DATA

INDEX = DATA / "index"
WEB = Path(__file__).parents[1] / "web" / "build"
METRICS = Path(__file__).parents[1] / "eval" / "results" / "summary.json"
FILM_ID = re.compile(r"^[0-9a-f]{16}$")
THUMB = re.compile(r"^\d{4}_\d\.jpg$")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "searcher"):  # les tests injectent le leur
        from frameseek.search import Searcher

        app.state.searcher = Searcher(INDEX)
    yield


app = FastAPI(title="Frameseek", lifespan=lifespan)


def _film_id(fid: str) -> str:
    if not FILM_ID.match(fid):
        raise HTTPException(404, "film inconnu")
    return fid


@app.get("/api/search")
def search(
    q: str = Query(min_length=1, max_length=200),
    limit: int = Query(12, ge=1, le=48),
    film: str | None = None,
):
    q = q.strip()
    if not q:
        raise HTTPException(422, "requête vide")
    return app.state.searcher.search(q, limit, _film_id(film) if film else None)


@app.get("/api/films")
def films():
    keys = ("id", "title", "year", "license", "source", "duration")
    return [{k: m[k] for k in keys} for m in app.state.searcher.films.values()]


@app.get("/api/metrics")
def metrics():
    if not METRICS.is_file():
        raise HTTPException(404, "aucune évaluation : lancer `frameseek eval`")
    return FileResponse(METRICS, media_type="application/json")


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
