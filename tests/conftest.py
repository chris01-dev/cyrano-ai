import subprocess

import pytest
import pytest_asyncio

from src.config import Config


def vram_mib() -> int:
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0])


@pytest.fixture
def cfg(tmp_path):
    return Config(recordings=str(tmp_path))


@pytest_asyncio.fixture(scope="session")
async def engines():
    """The real stack, loaded once for the whole run."""
    from src.server import Engines
    before = vram_mib()
    e = Engines(Config())
    e.vram_before = before
    try:
        await e.load()
        yield e
    finally:
        await e.unload()
