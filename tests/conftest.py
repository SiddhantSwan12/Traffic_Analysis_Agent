"""Make the script-style checks count under pytest.

tests/test_*.py from the original project record failures in a module-level list
and exit non-zero when run as scripts. Without this, pytest would report a pass
even when a check had failed.
"""
import pytest


@pytest.fixture(autouse=True)
def recorded_checks_must_pass(request):
    recorded = getattr(request.module, "FAILS", None)
    before = len(recorded) if recorded is not None else 0
    yield
    if recorded is not None and len(recorded) > before:
        pytest.fail("failed checks: " + "; ".join(recorded[before:]))
