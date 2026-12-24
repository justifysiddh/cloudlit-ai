import numpy as np
import pytest

from src.embeddings import TextEmbedder


class FakeSentenceTransformer:
    def __init__(self, vectors=None):
        self.vectors = vectors if vectors is not None else [[3.0, 4.0], [1.0, 0.0]]
        self.received_texts = None
        self.received_options = None

    def encode(self, texts, **kwargs):
        self.received_texts = texts
        self.received_options = kwargs
        return self.vectors


def test_encode_returns_float32_matrix_and_passes_normalization_options():
    model = FakeSentenceTransformer()
    embedder = TextEmbedder(model=model, batch_size=8)
    result = embedder.encode(["paper abstract", "research method"])
    assert result.shape == (2, 2)
    assert result.dtype == np.float32
    assert model.received_texts == ["paper abstract", "research method"]
    assert model.received_options["batch_size"] == 8
    assert model.received_options["normalize_embeddings"] is True
    assert model.received_options["convert_to_numpy"] is True


def test_empty_input_returns_empty_matrix_without_loading_model():
    embedder = TextEmbedder()
    result = embedder.encode([])
    assert result.shape == (0, 0)
    assert result.dtype == np.float32
    assert embedder._model is None


def test_single_string_is_rejected():
    embedder = TextEmbedder(model=FakeSentenceTransformer())
    with pytest.raises(TypeError):
        embedder.encode("not a list")


def test_non_string_item_is_rejected():
    embedder = TextEmbedder(model=FakeSentenceTransformer())
    with pytest.raises(TypeError):
        embedder.encode(["valid text", 123])


def test_blank_text_is_rejected():
    embedder = TextEmbedder(model=FakeSentenceTransformer())
    with pytest.raises(ValueError):
        embedder.encode(["   "])


def test_invalid_batch_size_is_rejected():
    with pytest.raises(ValueError):
        TextEmbedder(batch_size=0)


def test_unexpected_embedding_shape_is_rejected():
    model = FakeSentenceTransformer(vectors=[1.0, 2.0])
    embedder = TextEmbedder(model=model)
    with pytest.raises(ValueError):
        embedder.encode(["one text", "second text"])


def test_non_finite_embeddings_are_rejected():
    model = FakeSentenceTransformer(vectors=[[float("nan"), 0.0]])
    embedder = TextEmbedder(model=model)
    with pytest.raises(ValueError):
        embedder.encode(["one text"])
