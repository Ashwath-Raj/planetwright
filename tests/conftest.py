import pytest


def pytest_addoption(parser):
    parser.addoption("--all-seeds", action="store_true", help="check all 20 reference planets and not only two")


@pytest.fixture(scope="session")
def planet():
    from planetwright import build_planet
    return build_planet(8, level=5)
