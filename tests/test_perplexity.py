import math

import pytest

from rlmpq.eval.perplexity import (
    VAL_SUBSET_WINDOWS,
    make_windows,
    ppl_from_nll,
    select_windows,
)


def test_windows_are_exact_and_non_overlapping():
    ids = list(range(1030))
    w = make_windows(ids, 512)
    assert len(w) == 2 and all(len(x) == 512 for x in w)  # 6-token remainder dropped
    assert [t for x in w for t in x] == ids[:1024]  # contiguous, no overlap, no gap


def test_short_stream_gives_no_windows():
    assert make_windows(list(range(511)), 512) == []


def test_val_subset_is_prefix_of_val():
    w = make_windows(list(range(512 * (VAL_SUBSET_WINDOWS + 10))))
    sub, full = select_windows(w, "val_subset"), select_windows(w, "val")
    assert len(sub) == VAL_SUBSET_WINDOWS and len(full) == len(w)
    assert sub == full[:VAL_SUBSET_WINDOWS]


def test_unknown_split_rejected():
    with pytest.raises(ValueError):
        select_windows([], "train")


def test_ppl_is_token_weighted():
    # uniform model over a vocab of 100: NLL = ln(100) per token -> ppl = 100 regardless of count
    n = 511 * 3
    assert ppl_from_nll(n * math.log(100), n) == pytest.approx(100.0)
    # token-weighted != mean of window means when window sizes differ
    assert ppl_from_nll(1.0 * 10 + 3.0 * 30, 40) == pytest.approx(math.exp(2.5))
    with pytest.raises(ValueError):
        ppl_from_nll(0.0, 0)
