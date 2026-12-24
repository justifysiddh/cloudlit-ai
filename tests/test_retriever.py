import numpy as np
import pytest

from src.retriever import Retriever


class FakeEmbedder:
    def encode(self, texts):
        mapping = {
            "cell biology": [1.0, 0.0],
            "microscopy": [0.9, 0.1],
            "genomics": [0.0, 1.0],
            "What is cell biology?": [1.0, 0.0],
            "How does microscopy work?": [0.9, 0.1],
        }
        return np.asarray([mapping[text] for text in texts], dtype=np.float32)


def sample_chunks():
    return [
        {"text": "cell biology", "page_number": 1, "chunk_id": 0},
        {"text": "microscopy", "page_number": 2, "chunk_id": 1},
        {"text": "genomics", "page_number": 3, "chunk_id": 2},
    ]


def test_add_chunks_indexes_text_and_page_metadata():
    retriever = Retriever(embedder=FakeEmbedder())
    count = retriever.add_chunks(sample_chunks())
    assert count == 3
    assert retriever.vector_store.index.ntotal == 3


def test_retrieve_returns_ranked_passages_with_page_citations():
    retriever = Retriever(embedder=FakeEmbedder())
    retriever.add_chunks(sample_chunks())
    results = retriever.retrieve("What is cell biology?", top_k=2)
    assert len(results) == 2
    assert results[0]["page_number"] == 1
    assert results[0]["text"] == "cell biology"
    assert results[0]["score"] == pytest.approx(1.0)
    assert results[1]["page_number"] == 2


def test_empty_chunk_list_is_a_noop():
    retriever = Retriever(embedder=FakeEmbedder())
    assert retriever.add_chunks([]) == 0
    assert retriever.retrieve("What is cell biology?") == []


def test_chunk_without_page_number_is_rejected():
    retriever = Retriever(embedder=FakeEmbedder())
    with pytest.raises(ValueError):
        retriever.add_chunks([{"text": "content"}])


def test_blank_chunk_text_is_rejected():
    retriever = Retriever(embedder=FakeEmbedder())
    with pytest.raises(ValueError):
        retriever.add_chunks([{"text": "  ", "page_number": 1}])


def test_non_dictionary_chunk_is_rejected():
    retriever = Retriever(embedder=FakeEmbedder())
    with pytest.raises(TypeError):
        retriever.add_chunks(["not a dictionary"])


@pytest.mark.parametrize("question", ["", "   "])
def test_blank_question_is_rejected(question):
    retriever = Retriever(embedder=FakeEmbedder())
    with pytest.raises(ValueError):
        retriever.retrieve(question)


def test_non_string_question_is_rejected():
    retriever = Retriever(embedder=FakeEmbedder())
    with pytest.raises(TypeError):
        retriever.retrieve(123)


def test_invalid_top_k_is_rejected():
    retriever = Retriever(embedder=FakeEmbedder())
    with pytest.raises(ValueError):
        retriever.retrieve("What is cell biology?", top_k=0)
