import pytest

from stride.data.loaders import load_dataset


@pytest.fixture(scope="session")
def ds():
    return load_dataset()
