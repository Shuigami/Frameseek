import os

from frameseek.publish import changed, local_files


def test_local_files_lists_only_what_the_vps_serves(tmp_path):
    film = tmp_path / "index" / "0123456789abcdef"
    (film / "thumbs").mkdir(parents=True)
    for name in ("meta.json", "shots.json", "keyframes.json", "video.mp4", "siglip.npy"):
        (film / name).write_text("x")
    (film / "thumbs" / "0001_0.jpg").write_text("x")
    unfinished = tmp_path / "index" / "fedcba9876543210"
    unfinished.mkdir()
    (unfinished / "meta.json").write_text("x")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "bge_m3.onnx").write_text("x")

    files = local_files(tmp_path, tmp_path / "compose.yml")
    assert "data/index/0123456789abcdef/video.mp4" in files
    assert "data/index/0123456789abcdef/thumbs/0001_0.jpg" in files
    assert "data/index/0123456789abcdef/siglip.npy" not in files  # inutile pour servir
    assert not any("fedcba9876543210" in f for f in files)  # pas de vidéo : pas fini
    assert {"compose.yml", "data/models/bge_m3.onnx", "data/snapshots/shots.snapshot"} <= set(files)


def test_changed_compares_size_and_mtime(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text("123")
    b.write_text("123")
    os.utime(a, (1000, 1000))
    os.utime(b, (1000, 1000))
    local = {"a": a, "b": b, "c": a}
    remote = {"a": (3, 1000), "b": (3, 999)}
    assert changed(local, remote) == ["b", "c"]
