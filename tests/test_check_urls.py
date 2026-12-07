"""These tests check how the URL checker pulls links out of a file. They do not use the network.
"""
from tools.check_urls import extract_urls


def test_extract_urls_cuts_escaped_newline_and_skips_placeholder(tmp_path):
    """Check the two strings that used to look like broken links.

    The Perfetto address must be kept, and no returned link may contain a dollar sign or a
    backslash.
    """
    sample = tmp_path / "links.py"
    sample.write_text(
        's.append("open it in https://ui.perfetto.dev.\\n")\n'
        'echo "Open https://www.kaggle.com/code/$SLUG to read the log."\n',
        encoding="utf-8",
    )
    found = extract_urls(sample.read_text(encoding="utf-8"))
    assert "https://ui.perfetto.dev" in found
    assert all("$" not in url and "\\" not in url for url in found)
