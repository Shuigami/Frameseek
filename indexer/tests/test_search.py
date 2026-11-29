from frameseek.search import fuse, group_scenes

SHOTS = {
    "a": [[0, 10], [10, 20], [20, 30], [30, 40], [40, 50]],
    "b": [[0, 5], [5, 60]],
}


def test_image_rank_counts_once_per_shot():
    hits = fuse([("a", 1), ("a", 1), ("a", 3)], [], SHOTS)
    assert hits[("a", 1)].image_rank == 0 and hits[("a", 3)].image_rank == 2
    assert hits[("a", 1)].score > hits[("a", 3)].score


def test_dialogue_maps_to_overlapping_shots():
    w = {"film_id": "a", "t_start": 15, "t_end": 25, "text": "salut"}
    hits = fuse([], [w], SHOTS)
    assert set(hits) == {("a", 1), ("a", 2)}
    assert hits[("a", 1)].dialogue == w and hits[("a", 1)].sources == {"dialogue"}


def test_both_sources_beat_one():
    w = {"film_id": "a", "t_start": 41, "t_end": 45, "text": "x"}
    hits = fuse([("a", 0), ("a", 4)], [w], SHOTS)
    assert hits[("a", 4)].sources == {"image", "dialogue"}
    assert hits[("a", 4)].score > hits[("a", 0)].score


def test_neighbour_shots_merge_into_one_scene():
    hits = fuse([("a", 1), ("a", 2), ("b", 0), ("a", 4)], [], SHOTS)
    scenes = group_scenes(hits, SHOTS)
    assert [(s["film_id"], s["shot_ids"]) for s in scenes] == [
        ("a", [1, 2]),
        ("b", [0]),
        ("a", [4]),
    ]
    assert scenes[0]["t_start"] == 10 and scenes[0]["t_end"] == 30


def test_play_starts_just_before_the_line_in_a_long_shot():
    w = {"film_id": "b", "t_start": 50, "t_end": 55, "text": "fin"}
    (scene,) = group_scenes(fuse([], [w], SHOTS), SHOTS)
    assert scene["t_start"] == 5 and scene["t_play"] == 49
    assert scene["dialogue"] == w


def test_dialogue_wins_a_tie_with_image():
    w = {"film_id": "b", "t_start": 50, "t_end": 55, "text": "Gatekeepers"}
    scenes = group_scenes(fuse([("a", 0)], [w], SHOTS), SHOTS)
    assert scenes[0]["film_id"] == "b" and scenes[0]["score"] == scenes[1]["score"]


def test_limit():
    hits = fuse([("a", i) for i in (0, 2, 4)] + [("b", 0)], [], SHOTS)
    assert len(group_scenes(hits, SHOTS, limit=2)) == 2


def test_siglip_tokenizer_pads_and_truncates_like_hf():
    from frameseek.onnx_encoders import SiglipTokenizer

    class FakeSp:
        def encode(self, texts):
            return [[len(t)] * len(t) for t in texts]

    tok = SiglipTokenizer.__new__(SiglipTokenizer)
    tok.sp = FakeSp()
    short, long = tok(["Ab", "x" * 100])
    assert list(short[:3]) == [2, 2, 1] and not short[3:].any()  # <eos> puis remplissage
    assert len(long) == 64 and long[-1] == 1 and long[-2] == 100  # coupé, <eos> conservé
