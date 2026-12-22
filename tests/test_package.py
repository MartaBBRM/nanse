from importlib.metadata import version

import nanse


def test_installed_version_matches_source() -> None:
    assert version("nanse") == nanse.__version__
