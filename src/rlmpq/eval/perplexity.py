"""WikiText-2 perplexity (owner: A, task A1). Non-overlapping 512-token windows.

Splits (proposal sec. 3):
  val_subset: fixed small slice of the validation split, the RL reward. Size is DECISION A-4
              (it sets how many configs we can afford: time one eval on Colab first).
  val:        full validation split, for promoting top configs.
  test:       held out. Only final selected configs, once each.
"""


def wikitext2_ppl(model, tokenizer, split: str = "val_subset", seq_len: int = 512) -> float:
    raise NotImplementedError("A1")
