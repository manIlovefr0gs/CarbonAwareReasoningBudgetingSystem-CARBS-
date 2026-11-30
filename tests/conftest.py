import pytest

from fixtures import write_ci_csv, write_generator_output


@pytest.fixture
def gen_output(tmp_path):
    return write_generator_output(tmp_path / "results")


@pytest.fixture
def ci_csv(tmp_path):
    return write_ci_csv(tmp_path / "DE-2024-hourly.csv")
