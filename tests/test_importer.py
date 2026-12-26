"""Importer unit tests (chunking + parsing; no database)."""
from engram_cortex.importer import chunk_markdown, parse_frontmatter, engram_text


def test_heading_path_tracking():
    md = "# Top\n\nbody one\n\n## Sub\n\nbody two\n"
    chunks = chunk_markdown(md)
    heads = [h for h, _ in chunks]
    assert any(h == "Top" for h in heads)
    assert any(h == "Top > Sub" for h in heads)


def test_small_file_not_dropped():
    md = "# Rules\n\nUse uv for envs. Port 8083 canonical, one model at a time.\n"
    chunks = chunk_markdown(md)
    assert len(chunks) >= 1
    assert any("8083" in body for _, body in chunks)


def test_big_file_splits_bounded():
    md = "# Long\n\n" + " ".join(f"w{i} filler," for i in range(2000))
    chunks = chunk_markdown(md)
    assert len(chunks) > 5
    assert all(len(b) <= 1600 for _, b in chunks)  # CHUNK_MAX + slack


def test_frontmatter_parsed():
    meta, body = parse_frontmatter("---\ntitle: X\ntags: [a, b]\n---\nReal body here.\n")
    assert meta["title"] == "X"
    assert body.strip() == "Real body here."


def test_frontmatter_absent():
    meta, body = parse_frontmatter("# Just heading\ntext\n")
    assert meta == {}
    assert body.startswith("# Just heading")


def test_engram_text_prefix():
    assert engram_text("T", "H", "B").startswith("T | H")
    assert engram_text("", "", "B") == "B"
