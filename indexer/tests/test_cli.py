import pytest

from frameseek.cli import main


def test_index_requires_film():
    with pytest.raises(SystemExit):
        main(["index"])


def test_index_stub_returns_nonzero():
    assert main(["index", "sintel.mkv"]) == 1
