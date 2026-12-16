import pytest
from utils.device import get_device


@pytest.fixture
def device():
    return get_device()
