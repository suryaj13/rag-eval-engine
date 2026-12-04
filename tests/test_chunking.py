import pytest

from rageval.chunking import chunk_text


def test_overlap_and_ids():
    text = " ".join(str(i) for i in range(10))
    chunks = chunk_text("d", text, size=4, overlap=2)
    assert [c.id for c in chunks] == ["d#0", "d#1", "d#2", "d#3"]
    assert chunks[0].text == "0 1 2 3"
    assert chunks[1].text.startswith("2 3")
    assert chunks[-1].text.endswith("9")


def test_empty_and_bad_args():
    assert chunk_text("d", "   ") == []
    with pytest.raises(ValueError):
        chunk_text("d", "x", size=4, overlap=4)
