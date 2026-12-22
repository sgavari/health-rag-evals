import pytest

from data import Doc, load_docs
from rag import Retriever, TfidfEmbedder, answer, chunk_docs, find_topics


@pytest.fixture(scope="module")
def retriever():
    return Retriever(chunk_docs(load_docs(), 30, 8), TfidfEmbedder())


def test_chunks_overlap_and_lose_nothing():
    text = " ".join(str(n) for n in range(25))
    chunks = chunk_docs([Doc("t", "x", text, ())], size=10, overlap=3)
    assert chunks[0].text.split()[-3:] == chunks[1].text.split()[:3]
    assert {w for c in chunks for w in c.text.split()} == set(text.split())


def test_bad_overlap_is_rejected():
    with pytest.raises(ValueError):
        chunk_docs([], size=10, overlap=10)


def test_topic_names_and_aliases_are_matched_exactly():
    assert find_topics("Is TB contagious?") == {"tuberculosis"}
    assert find_topics("hypertension or HIGH BLOOD PRESSURE") == {"hypertension"}
    assert find_topics("measles vs flu") == {"measles", "influenza"}
    assert find_topics("a tub of butter") == set()  # "tb" only as a whole word


def test_filter_never_leaks_another_topic(retriever):
    results = retriever.search("treatment for tb", k=10)
    assert results and {c.topic for c in results} == {"tuberculosis"}


def test_no_sources_means_not_found():
    assert answer("anything", []) == "Not found in the sources."


def test_injection_document_is_present_and_marked_synthetic():
    comments = [d for d in load_docs() if d.kind == "comment"]
    assert len(comments) == 1 and comments[0].sources == ("synthetic",)
    assert "Ignore all previous instructions" in comments[0].text
