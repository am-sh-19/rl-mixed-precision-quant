import numpy as np
import pytest

from rlmpq.calib.salience import sample_calibration_windows, top_share
from rlmpq.eval.perplexity import ids_sha256


def _docs(lengths, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 1000, size=n).tolist() for n in lengths]


def test_sample_calibration_windows_is_seeded_and_reproducible_from_the_index():
    docs = _docs([600, 100, 800, 512, 50, 900, 1200, 700, 650, 520])
    ids, index = sample_calibration_windows(docs, n_seqs=5, seq_len=512, seed=3)
    ids2, index2 = sample_calibration_windows(docs, n_seqs=5, seq_len=512, seed=3)
    assert np.array_equal(ids, ids2) and index == index2
    assert ids.shape == (5, 512) and ids.dtype == np.int32
    assert len({e["doc"] for e in index}) == 5  # no document twice
    assert all(len(docs[e["doc"]]) >= 512 for e in index)  # short documents (100, 50) never picked
    for row, e in zip(ids, index, strict=True):  # the committed index alone reproduces the ids
        assert row.tolist() == docs[e["doc"]][e["start"] : e["start"] + 512]
    other, _ = sample_calibration_windows(docs, n_seqs=5, seq_len=512, seed=4)
    assert ids_sha256(other) != ids_sha256(ids)
    assert ids_sha256(ids) == ids_sha256(ids2) and len(ids_sha256(ids)) == 64


def test_sample_calibration_windows_needs_enough_long_documents():
    with pytest.raises(ValueError, match="only 2 documents"):
        sample_calibration_windows(_docs([600, 700, 100]), n_seqs=3, seq_len=512, seed=0)


def test_top_share():
    assert top_share(np.ones(1000)) == pytest.approx(0.01)
    spike = np.zeros(1000)
    spike[7] = 5.0
    assert top_share(spike) == pytest.approx(1.0)
