import numpy as np
import pytest

from safeserve import ProbeRegistry, ProbeSignal, Role, SignalCache, SignalProcessor
from safeserve.channel import RoleMap
from safeserve.testing import ToyTokenizer


@pytest.fixture
def tok():
    return ToyTokenizer()


@pytest.fixture
def registry():
    return ProbeRegistry([
        ProbeSignal("p_inj", Role.TOOL_RESPONSE, [], "window_peak", 16, 4, 0.0),
        ProbeSignal("p_tool", Role.TOOL_CALL, [], "max", threshold=0.0),
    ])


@pytest.fixture
def processor(registry):
    return SignalProcessor(registry, SignalCache(16))


def role_map(*parts):
    """``role_map((32, Role.USER), (48, Role.TOOL_RESPONSE))`` -> RoleMap with one unit per part."""
    rm = RoleMap(16)
    for n, role in parts:
        rm.append(n, role, role.value)
    return rm


def onehot(n_pages, weights):
    row = np.zeros(n_pages)
    for p, w in weights.items():
        row[p] = w
    return row / row.sum()
