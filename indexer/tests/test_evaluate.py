import pytest

from frameseek.evaluate import hit_rank, metrics

FILMS = {"sintel": "f1", "tos": "f2"}


def scene(film, s, e):
    return {"film_id": film, "t_start": s, "t_end": e}


def test_hit_rank_needs_same_film_and_overlap():
    targets = [{"film": "sintel", "t_start": 100, "t_end": 110}]
    scenes = [scene("f2", 100, 110), scene("f1", 90, 100), scene("f1", 105, 120)]
    assert (
        hit_rank(scenes, targets, FILMS) == 2
    )  # f2 : mauvais film ; [90,100] touche sans chevaucher


def test_hit_rank_any_target_counts():
    targets = [
        {"film": "tos", "t_start": 0, "t_end": 5},
        {"film": "sintel", "t_start": 50, "t_end": 60},
    ]
    assert hit_rank([scene("f1", 55, 58)], targets, FILMS) == 0
    assert hit_rank([scene("f1", 0, 5)], targets, FILMS) is None


def test_metrics():
    m = metrics([0, 4, None, 9], [10, 20, 30, 40])
    assert m["recall@1"] == 0.25 and m["recall@5"] == 0.5 and m["recall@10"] == 0.75
    assert m["mrr"] == pytest.approx((1 + 1 / 5 + 1 / 10) / 4, abs=1e-4)
    assert m["latency_p50_ms"] == 25
