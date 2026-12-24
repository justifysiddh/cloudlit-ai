import numpy as np
import pytest

from src.vector_store import FaissVectorStore


def test_add_and_search_returns_nearest_metadata():
    store = FaissVectorStore()
    store.add(
        [[1.0, 0.0], [0.0, 1.0], [0.8, 0.2]],
        [{"page_number": 1}, {"page_number": 2}, {"page_number": 3}],
    )
    results = store.search([1.0, 0.0], top_k=2)
    assert len(results) == 2
    assert results[0]["metadata"]["page_number"] == 1
    assert results[1]["metadata"]["page_number"] == 3
    assert results[0]["score"] == pytest.approx(1.0)


def test_vectors_are_normalized_for_cosine_similarity():
    store = FaissVectorStore()
    store.add([[10.0, 0.0], [0.0, 2.0]])
    results = store.search([5.0, 0.0])
    assert results[0]["score"] == pytest.approx(1.0)


def test_empty_store_returns_empty_results():
    assert FaissVectorStore().search([1.0, 0.0]) == []


def test_metadata_count_must_match_vectors():
    store = FaissVectorStore()
    with pytest.raises(ValueError):
        store.add([[1.0, 0.0]], [])


def test_wrong_dimension_is_rejected():
    store = FaissVectorStore(dimension=3)
    with pytest.raises(ValueError):
        store.add([[1.0, 0.0]])


@pytest.mark.parametrize(
    "vectors",
    [[], [[1.0, 0.0], [float("nan"), 1.0]], [[0.0, 0.0]]],
)
def test_invalid_vectors_are_rejected(vectors):
    store = FaissVectorStore()
    with pytest.raises(ValueError):
        store.add(vectors)


def test_invalid_top_k_is_rejected():
    store = FaissVectorStore()
    store.add([[1.0, 0.0]])
    with pytest.raises(ValueError):
        store.search([1.0, 0.0], top_k=0)


def test_query_dimension_is_checked():
    store = FaissVectorStore()
    store.add([[1.0, 0.0]])
    with pytest.raises(ValueError):
        store.search([1.0, 0.0, 0.0])


def test_metadata_defaults_to_empty_dicts():
    store = FaissVectorStore()
    store.add([[1.0, 0.0], [0.0, 1.0]])
    results = store.search([1.0, 0.0], top_k=2)
    assert all(result["metadata"] == {} for result in results)
