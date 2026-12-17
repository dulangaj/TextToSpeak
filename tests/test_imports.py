import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parents[1] / "src")


def run(code):
    return subprocess.run(
        [sys.executable, "-c", code], env={"PYTHONPATH": SRC}, capture_output=True, text=True, timeout=30
    )


def test_client_imports_without_numpy():
    result = run(
        "import sys; sys.modules['numpy'] = None\n"
        "import speakctl.client\n"
        "from speakctl import SpeakClient, SpeakError, DEFAULT_VOICE\n"
        "assert 'speakctl.server' not in sys.modules\n"
        "assert 'speakctl.engine' not in sys.modules\n"
        "try:\n"
        "    from speakctl import TTSEngine\n"
        "except ImportError:\n"
        "    print('engine-needs-numpy')\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "engine-needs-numpy"


def test_engine_names_load_lazily():
    result = run("import speakctl, sys; speakctl.TTSEngine; speakctl.Job; print('speakctl.engine' in sys.modules)")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True"


def test_spacy_and_misaki_do_not_import_torch():
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is installed in this environment")
    if importlib.util.find_spec("spacy") is None or importlib.util.find_spec("misaki") is None:
        pytest.skip("spacy/misaki not installed")
    result = run(
        "import sys, spacy, misaki.en\n"
        "for mod in ('torch', 'spacy_curated_transformers', 'transformers'):\n"
        "    assert mod not in sys.modules, f'unexpectedly imported {mod}'\n"
        "print('ok')\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
