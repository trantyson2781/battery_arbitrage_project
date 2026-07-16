import pytest

from battery_arbitrage.data import WINDOWS, load_hourly


@pytest.fixture(scope="session")
def hourly_jul_2023():
    """Real July 2023 prices, read from the committed cache.

    Tests read the cache rather than the network on purpose: the suite must
    pass offline and deterministically. If this raises, the parquet under
    data/ is missing -- regenerate with `python scripts/build_cache.py`.
    """
    return load_hourly(*WINDOWS["jul_2023"])
