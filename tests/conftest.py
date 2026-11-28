import pytest

from ecgml.common import DATA, MODELS, REPORTS


def require(path):
    if not path.exists():
        pytest.skip(f'{path} not generated yet; run the pipeline stages first')
    return path


@pytest.fixture
def manifest_path():
    return require(DATA / 'splits' / 'split_manifest.json')


@pytest.fixture
def audit_path():
    return require(REPORTS / 'data' / 'data_audit.json')


@pytest.fixture
def selected_model():
    return require(MODELS / 'selected' / 'model_card.json').parent
