from frameseek.encoders import sparse_weights
from frameseek.pipeline import dialogue_windows, keyframe_times


def words(*specs):
    """("Bonjour.", 0.0, 0.5) → mot au format Whisper."""
    return [{"w": " " + w, "s": s, "e": e} for w, s, e in specs]


def test_keyframe_times():
    assert keyframe_times(10, 12) == [11]  # plan court : le milieu
    assert len(keyframe_times(0, 7)) == 2
    t = keyframe_times(0, 60)
    assert len(t) == 3 and all(0 < x < 60 for x in t) and t == sorted(t)


def test_windows_overlap_by_one_sentence():
    w = words(*[(f"Phrase{i}.", i * 2.0, i * 2.0 + 1) for i in range(5)])
    win = dialogue_windows(w)
    assert [x["text"] for x in win] == [
        "Phrase0. Phrase1. Phrase2.",
        "Phrase2. Phrase3. Phrase4.",
    ]
    assert win[0]["t_start"] == 0.0 and win[0]["t_end"] == 5.0


def test_windows_never_cross_a_long_silence():
    # le cas Whisper de Tears of Steel : une réplique, une minute de musique, une autre réplique
    w = words(
        ("This", 62.4, 62.6),
        ("is", 62.6, 62.8),
        ("freaky", 62.8, 63.2),
        ("Shouldn't", 117.0, 117.4),
        ("you?", 117.4, 118.0),
    )
    win = dialogue_windows(w)
    assert [x["text"] for x in win] == ["This is freaky", "Shouldn't you?"]
    assert all(x["t_end"] - x["t_start"] < 5 for x in win)


def test_short_silence_splits_sentences_without_punctuation():
    w = words(("a", 0, 0.5), ("b", 3, 3.5), ("c", 6, 6.5), ("d", 9, 9.5))
    assert [x["text"] for x in dialogue_windows(w, size=2, stride=1)] == ["a b", "b c", "c d"]


def test_windows_empty():
    assert dialogue_windows([]) == []


def test_sparse_weights_keeps_max_and_skips_specials():
    assert sparse_weights([0, 5, 7, 5, 2], [0.9, 0.1, 0.0, 0.4, 0.3], skip={0, 2}) == {5: 0.4}
