from pathlib import Path

from frameseek.cli import load_corpus, main

CORPUS = Path(__file__).parents[2] / "corpus.toml"


def test_corpus_loads():
    films = load_corpus(CORPUS)
    assert films and all(f.title and f.license for f in films)


def test_unknown_key_is_rejected():
    assert main(["--corpus", str(CORPUS), "index", "nope"]) == 2


def test_unknown_eval_config_is_rejected():
    assert main(["eval", "--config", "nope"]) == 2


def test_missing_file_is_rejected(tmp_path):
    corpus = tmp_path / "c.toml"
    corpus.write_text('[films.x]\nfile = "absent.mkv"\ntitle = "X"\n', encoding="utf-8")
    assert main(["--corpus", str(corpus), "index"]) == 2
