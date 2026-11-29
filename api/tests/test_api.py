import pytest
from fastapi.testclient import TestClient

import main


class FakeSearcher:
    film = {"id": "0123456789abcdef", "title": "Test", "year": 2020}
    films = {film["id"]: {**film, "license": "CC BY 4.0", "source": "x", "duration": 60.0}}
    calls = 0

    def search(self, q, limit, film):
        self.calls += 1
        return {"query": q, "limit": limit, "film": film, "scenes": []}


@pytest.fixture
def client():
    main.app.state.searcher = FakeSearcher()
    main._search.cache_clear()
    main._recent.clear()
    return TestClient(main.app)  # sans `with` : le lifespan ne charge pas les vrais modèles


def test_search_passes_params(client):
    r = client.get("/api/search", params={"q": "  un lama ", "limit": 5})
    assert r.status_code == 200
    assert r.json() == {"query": "un lama", "limit": 5, "film": None, "scenes": []}


@pytest.mark.parametrize(
    "params",
    [{"q": ""}, {"q": "   "}, {"q": "x" * 201}, {"q": "a", "limit": 0}, {"q": "a", "limit": 49}],
)
def test_search_rejects_bad_input(client, params):
    assert client.get("/api/search", params=params).status_code == 422


def test_search_rejects_malformed_film_id(client):
    assert client.get("/api/search", params={"q": "a", "film": "../etc"}).status_code == 404


def test_films(client):
    assert client.get("/api/films").json()[0]["title"] == "Test"


@pytest.mark.parametrize(
    "url",
    [
        "/thumbs/0123456789abcdef/..%2F..%2Fmeta.json",
        "/thumbs/0123456789abcdef/meta.json",
        "/thumbs/..%2F..%2Fpyproject.toml/0001_0.jpg",
        "/media/..%2Fsecret.mp4",
        "/media/0123456789abcdef.mp4",
    ],
)
def test_files_outside_whitelist_are_404(client, url):
    assert client.get(url).status_code == 404


def test_repeated_search_is_cached(client):
    for _ in range(3):
        client.get("/api/search", params={"q": "un lama"})
    assert main.app.state.searcher.calls == 1


def test_search_rate_limited_per_ip(client):
    for i in range(main.SEARCH_PER_MINUTE):
        assert client.get("/api/search", params={"q": f"q{i}"}).status_code == 200
    r = client.get("/api/search", params={"q": "encore"})
    assert r.status_code == 429 and r.headers["retry-after"] == "60"


def test_metrics_adds_production_run(client, tmp_path, monkeypatch):
    (tmp_path / "summary.json").write_text('{"hardware": "GPU"}', encoding="utf-8")
    monkeypatch.setattr(main, "METRICS", tmp_path / "summary.json")
    monkeypatch.setattr(main, "METRICS_VPS", tmp_path / "vps.json")
    assert client.get("/api/metrics").json() == {"hardware": "GPU"}
    (tmp_path / "vps.json").write_text('{"hardware": "VPS"}', encoding="utf-8")
    assert client.get("/api/metrics").json()["production"] == {"hardware": "VPS"}
