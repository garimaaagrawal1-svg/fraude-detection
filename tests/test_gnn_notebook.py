"""Static checks of notebooks/02_gnn_colab.ipynb (it needs Colab, Drive and a GPU, so it is not executed here).

The checks confirm that the notebook is valid, stores no outputs, parses as Python, pins the same library
versions as requirements.txt, does every step the task asks for, and only uses command-line flags that
``python -m src.run_gnn`` really accepts.
"""

import ast
import re
import shlex

import nbformat
import pytest

from src import config
from src.run_gnn import parse_args

NOTEBOOK = config.NOTEBOOKS_DIR / "02_gnn_colab.ipynb"
pytestmark = pytest.mark.skipif(not NOTEBOOK.exists(), reason="notebook not generated")


@pytest.fixture(scope="module")
def nb():
    return nbformat.read(NOTEBOOK, 4)


def code_sources(nb):
    return [c.source for c in nb.cells if c.cell_type == "code"]


def test_notebook_is_valid_and_has_no_stored_outputs(nb):
    nbformat.validate(nb)
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in nb.cells if c.cell_type == "code")
    assert nb.metadata.get("accelerator") == "GPU"


def test_code_cells_are_valid_python_apart_from_shell_and_magic_lines(nb):
    for i, source in enumerate(code_sources(nb)):
        lines = []
        for line in source.splitlines():
            indent = line[: len(line) - len(line.lstrip())]
            lines.append(indent + "pass" if line.lstrip().startswith(("!", "%")) else line)
        ast.parse("\n".join(lines), filename=f"cell {i}")


def test_pinned_versions_equal_requirements(nb):
    req = (config.ROOT_DIR / "requirements.txt").read_text(encoding="utf-8")
    torch_v = re.search(r"^torch==([\w.]+)", req, re.M).group(1)
    pyg_v = re.search(r"^torch-geometric==([\w.]+)", req, re.M).group(1)
    text = "\n".join(code_sources(nb))
    assert f'TORCH_VERSION = "{torch_v}"' in text and f'PYG_VERSION = "{pyg_v}"' in text


def test_notebook_does_every_requested_step(nb):
    text = "\n".join(code_sources(nb))
    for needle, why in [("pip", "install"), ("drive.mount", "mount Drive"), ("git clone", "pull the repo"),
                        ("gnn_colab_inputs.zip", "unpack the inputs"), ("python -m src.run_gnn", "train"),
                        ("p2_gnn.csv", "results table"), ("models/embeddings", "embeddings"), ("make_archive", "zip outputs"),
                        ("files.download", "download")]:
        assert needle in text, f"notebook does not {why} ({needle!r})"


def test_every_training_command_uses_flags_the_cli_accepts(nb):
    commands = [m.group(1) for src in code_sources(nb) for m in re.finditer(r"python -m src\.run_gnn\s*(.*)", src)]
    assert len(commands) >= 2
    for command in commands:
        argv = shlex.split(re.sub(r"\{[^}]*\}", "", command))
        args = parse_args(argv)  # raises SystemExit on an unknown flag or value
        assert not args.small and not args.prepare_inputs  # Colab runs the real training
