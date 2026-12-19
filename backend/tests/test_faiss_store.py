import numpy as np

from app.services.faiss_store import FaissStore


def test_search_ranks_by_cosine_and_survives_restart(tmp_path):
    store = FaissStore(tmp_path)
    assert store.search(np.ones((1, 3)), 5) == []
    store.add(np.array([[1, 0, 0], [0, 5, 0]]), [{"text": "a"}, {"text": "b"}])
    hits = FaissStore(tmp_path).search(np.array([[0, 1, 0]]), 5)
    assert [h[0]["text"] for h in hits] == ["b", "a"]
    assert abs(hits[0][1] - 1.0) < 1e-6
