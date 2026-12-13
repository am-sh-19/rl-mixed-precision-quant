"""The README's results blocks must equal what scripts/b9_table.py, b10_table.py and b11_table.py render."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_b9_block_matches_committed_rows(monkeypatch):
    monkeypatch.chdir(ROOT)  # fp16_reference and find_val_row read results/ relative to the repo root
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import b9_table

    assert b9_table.readme_block((ROOT / "README.md").read_text()) == b9_table.render()


def test_readme_b10_block_matches_committed_rows(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import b10_table

    text = (ROOT / "README.md").read_text()
    assert b10_table.readme_block(text, b10_table.BEGIN, b10_table.END) == b10_table.render()


def test_readme_b11_block_matches_committed_rows(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import b11_table

    text = (ROOT / "README.md").read_text()
    assert b11_table.readme_block(text, b11_table.BEGIN, b11_table.END) == b11_table.render()
