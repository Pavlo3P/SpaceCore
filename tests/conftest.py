from __future__ import annotations
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _restore_ambient_check_level():
    """Restore the ambient validation level after each test.

    ``check_level`` moved off :class:`Context` onto the bound object; a test may
    set the process-wide ambient default via ``sc.set_check_level(...)`` to build
    objects at a given level. This fixture snapshots and restores it so that
    setting cannot leak between tests (avoids the Erratic Test smell).
    """
    import spacecore as sc

    previous = sc.get_check_level()
    yield
    sc.set_check_level(previous)


def pytest_addoption(parser):
    parser.addoption("--check-api-coverage", action="store_true",
                     help="Check declared unit coverage after a full tests/ run.")


def pytest_collection_modifyitems(items):
    for item in items:
        for mark in item.iter_markers("covers"):
            relative = item.path.relative_to(ROOT)
            if (not relative.parts or relative.parts[0] != "tests"
                    or relative.parts[:2] == ("tests", "integration")):
                raise pytest.UsageError(f"{item.nodeid}: covers belongs on a unit test")
            if not mark.args or not all(isinstance(name, str) for name in mark.args):
                raise pytest.UsageError(f"{item.nodeid}: covers takes public API names")
        names = {name for mark in item.iter_markers("covers") for name in mark.args}
        if names and hasattr(item, "callspec"):
            from tests.test_api_coverage import parameterized_targets

            extra = parameterized_targets(names, item.callspec.params)
            if extra:
                item.add_marker(pytest.mark.covers(*sorted(extra)))
        for mark in item.iter_markers("regression"):
            if len(mark.args) != 1 or not isinstance(mark.args[0], str):
                raise pytest.UsageError(f"{item.nodeid}: regression takes one report slug")


_COVERED = pytest.StashKey[set[str]]()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    if not item.config.getoption("--check-api-coverage") or report.when != "call":
        return
    markers = list(item.iter_markers("covers"))
    if markers and report.passed and not hasattr(report, "wasxfail"):
        covered = item.config.stash.setdefault(_COVERED, set())
        for mark in markers:
            covered.update(mark.args)


def pytest_sessionfinish(session, exitstatus):
    if not session.config.getoption("--check-api-coverage") or session.config.option.collectonly:
        return
    if exitstatus != pytest.ExitCode.OK:
        return
    from tests.test_api_coverage import check_session

    gaps = check_session(session, session.config.stash.get(_COVERED, set()))
    if gaps:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        for label, names in gaps.items():
            reporter.write_sep("=", label)
            reporter.write_line("\n".join(names))
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
