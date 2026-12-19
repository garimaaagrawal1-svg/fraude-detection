"""Smoke tests: the config module imports, the project layout exists and seeding is reproducible."""

import random

import numpy as np
import pytest

from src import config


def test_seed_is_42():
    assert config.SEED == 42


@pytest.mark.parametrize("path", config.PROJECT_DIRS, ids=lambda p: p.name)
def test_project_dirs_exist(path):
    assert path.is_dir(), f"Missing project directory: {path}"


def test_set_seed_is_reproducible():
    config.set_seed()
    first = (random.random(), np.random.rand(3).tolist())
    config.set_seed()
    second = (random.random(), np.random.rand(3).tolist())
    assert first == second


def test_set_seed_is_reproducible_for_torch():
    torch = pytest.importorskip("torch")
    config.set_seed()
    first = torch.rand(3).tolist()
    config.set_seed()
    assert torch.rand(3).tolist() == first
