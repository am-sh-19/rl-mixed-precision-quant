"""The README's B9 results block must equal what scripts/b9_table.py renders from the committed rows."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_b9_block_matches_committed_rows(monkeypatch):
    monkeypatch.chdir(ROOT)  # fp16_reference and find_val_row read results/ relative to the repo root
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import b9_table

    assert b9_table.readme_block((ROOT / "README.md").read_text()) == b9_table.render()
