from __future__ import annotations

from collections import Counter

import pytest


def _description(item: pytest.Item) -> str:
    """Return a readable description of the test contract."""
    obj = getattr(item, "obj", None)
    doc = getattr(obj, "__doc__", None)

    if doc and doc.strip():
        return doc.strip().splitlines()[0]

    name = getattr(item, "originalname", None) or item.name

    return name.removeprefix("test_").replace("_", " ")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """
    Attach the test contract to the pytest report.

    User properties are also transported by pytest-xdist.
    """
    outcome = yield
    report = outcome.get_result()

    report.user_properties.append(("lx_ai_test_contract", _description(item)))


class LXAITestReporter:
    """Report completed test outcomes through pytest's terminal reporter."""

    def __init__(self, terminal):
        self.terminal = terminal
        self.reports = {}
        self.counts = Counter()

    def pytest_runtest_logreport(self, report):
        reports = self.reports.setdefault(report.nodeid, {})
        reports[report.when] = report

        if report.when != "teardown":
            return

        self.reports.pop(report.nodeid, None)

        description = dict(report.user_properties).get(
            "lx_ai_test_contract",
            report.nodeid,
        )

        failures = [result for result in reports.values() if result.failed]

        skipped = [result for result in reports.values() if result.skipped]

        call = reports.get("call")

        if failures:
            status = "FAIL"
            colour = {"red": True}

        elif skipped:
            expected_failure = any(hasattr(result, "wasxfail") for result in skipped)

            status = "XFAIL" if expected_failure else "SKIP"
            colour = {"yellow": True}

        elif call is not None and hasattr(call, "wasxfail"):
            status = "XPASS"
            colour = {"yellow": True}

        elif call is not None and call.passed:
            status = "PASS"
            colour = {"green": True}

        else:
            status = "INCOMPLETE"
            colour = {"yellow": True}

        self.counts[status] += 1

        duration = sum(result.duration for result in reports.values())

        self.terminal.write_line(
            f"[{status}] {report.nodeid}",
            bold=True,
            **colour,
        )

        self.terminal.write_line(
            f"  Contract: {description}",
            **colour,
        )

        self.terminal.write_line(
            f"  Duration: {duration:.3f}s",
            **colour,
        )

        for failure in failures:
            self.terminal.write_line(
                f"  Failed phase: {failure.when}",
                red=True,
            )

            self.terminal.write_line(
                f"  Details: {failure.longreprtext}",
                red=True,
            )

        for result in skipped:
            self.terminal.write_line(
                f"  Reason: {result.longrepr}",
                yellow=True,
            )

    def pytest_terminal_summary(
        self,
        terminalreporter,
        exitstatus,
        config,
    ):
        terminalreporter.write_sep(
            "=",
            "LX-AI REGRESSION TEST SUMMARY",
            bold=True,
        )

        terminalreporter.write_line(
            f"Passed: {self.counts['PASS']}",
            green=True,
        )

        terminalreporter.write_line(
            f"Failed: {self.counts['FAIL']}",
            red=True,
        )

        terminalreporter.write_line(
            f"Skipped: {self.counts['SKIP']}",
            yellow=True,
        )

        terminalreporter.write_line(
            f"Expected failures: {self.counts['XFAIL']}",
            yellow=True,
        )

        terminalreporter.write_line(
            f"Unexpected passes: {self.counts['XPASS']}",
            yellow=True,
        )

        terminalreporter.write_line(
            f"Incomplete: {self.counts['INCOMPLETE']}",
            yellow=True,
        )

        terminalreporter.write_line(
            f"Pytest exit status: {exitstatus}",
            green=exitstatus == 0,
            red=exitstatus != 0,
        )


def pytest_configure(config):
    """
    Register the reporter only in the terminal-owning process.

    Parallel pytest workers must not print duplicate reports.
    """
    if hasattr(config, "workerinput"):
        return

    terminal = config.pluginmanager.get_plugin("terminalreporter")

    if terminal is not None:
        config.pluginmanager.register(
            LXAITestReporter(terminal),
            "lx-ai-contract-reporter",
        )
