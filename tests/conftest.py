from __future__ import annotations

import os
from collections import Counter

import pytest


# ============================================================
# ISOLATED DJANGO TEST ENVIRONMENT
# ============================================================

# Explicit assignments are intentional.
# The development shell may already contain PostgreSQL settings.

os.environ["DJANGO_SETTINGS_MODULE"] = "lx_ai.settings.settings_test"

os.environ["DJANGO_ENV"] = "development"

os.environ["DB_BACKEND"] = "sqlite"


# ============================================================
# TEST CONTRACT DESCRIPTION
# ============================================================


def _description(item: pytest.Item) -> str:
    """
    Return a readable description of the test contract.

    Prefer the test function's docstring and fall back to
    its function name when no docstring is available.
    """

    obj = getattr(item, "obj", None)
    doc = getattr(obj, "__doc__", None)

    if doc and doc.strip():
        return doc.strip().splitlines()[0]

    name = getattr(item, "originalname", None) or item.name

    return name.removeprefix("test_").replace("_", " ")


# ============================================================
# TEST REPORT METADATA
# ============================================================


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """
    Attach the test contract to every pytest phase report.

    User properties are also transported by pytest-xdist,
    allowing parallel workers to report their test contracts
    to the controlling process.
    """

    outcome = yield
    report = outcome.get_result()

    report.user_properties.append(("lx_ai_test_contract", _description(item)))


# ============================================================
# COLOUR-CODED REGRESSION TEST REPORTER
# ============================================================


class LXAITestReporter:
    """
    Report completed test outcomes through pytest's
    terminal reporter.

    Supported outcomes:

        PASS       - Successful test
        FAIL       - Setup, execution or teardown failure
        SKIP       - Skipped test
        XFAIL      - Expected failure
        XPASS      - Unexpected pass
        INCOMPLETE - Test did not complete normally
    """

    def __init__(self, terminal):
        self.terminal = terminal
        self.reports = {}
        self.counts = Counter()

    # --------------------------------------------------------
    # COLLECTION ERRORS
    # --------------------------------------------------------

    def pytest_collectreport(self, report):
        """
        Report import, configuration and collection failures.

        Collection failures occur before normal test execution
        and must not be reported as successful tests.
        """

        if not report.failed:
            return

        self.counts["COLLECTION_ERROR"] += 1

        self.terminal.write_line(
            f"\n[COLLECTION ERROR] {report.nodeid}",
            red=True,
            bold=True,
        )

        self.terminal.write_line(
            "  Test module could not be collected.",
            red=True,
        )

        self.terminal.write_line(
            f"  Details: {report.longrepr}",
            red=True,
        )

    # --------------------------------------------------------
    # TEST EXECUTION REPORTS
    # --------------------------------------------------------

    def pytest_runtest_logreport(self, report):
        """
        Collect setup, call and teardown reports.

        A test is reported as successful only after its
        teardown phase has completed successfully.
        """

        reports = self.reports.setdefault(
            report.nodeid,
            {},
        )

        reports[report.when] = report

        if report.when != "teardown":
            return

        self.reports.pop(
            report.nodeid,
            None,
        )

        description = dict(report.user_properties).get(
            "lx_ai_test_contract",
            report.nodeid,
        )

        failures = [result for result in reports.values() if result.failed]

        skipped = [result for result in reports.values() if result.skipped]

        call = reports.get("call")

        # ----------------------------------------------------
        # DETERMINE FINAL TEST STATUS
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # TEST CONTRACT AND RESULT
        # ----------------------------------------------------

        self.terminal.write_line(
            f"\n[{status}] {report.nodeid}",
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

        # ----------------------------------------------------
        # SUCCESS DIAGNOSTICS
        # ----------------------------------------------------

        if status == "PASS":
            self.terminal.write_line(
                "  Result: All test assertions passed "
                "and teardown completed successfully.",
                green=True,
            )

        # ----------------------------------------------------
        # FAILURE DIAGNOSTICS
        # ----------------------------------------------------

        for failure in failures:
            self.terminal.write_line(
                f"  Failed phase: {failure.when}",
                red=True,
                bold=True,
            )

            self.terminal.write_line(
                f"  Details: {failure.longreprtext}",
                red=True,
            )

        # ----------------------------------------------------
        # SKIPPED AND EXPECTED FAILURE DIAGNOSTICS
        # ----------------------------------------------------

        for result in skipped:
            self.terminal.write_line(
                f"  Reason: {result.longrepr}",
                yellow=True,
            )

        if status == "XPASS":
            self.terminal.write_line(
                "  Warning: Test passed despite being marked as an expected failure.",
                yellow=True,
            )

    # --------------------------------------------------------
    # FINAL REGRESSION SUMMARY
    # --------------------------------------------------------

    def pytest_terminal_summary(
        self,
        terminalreporter,
        exitstatus,
        config,
    ):
        """
        Print a consolidated regression summary.

        Pytest's exit status remains authoritative, including
        collection errors and coverage-threshold failures.
        """

        # Tests that started but never completed teardown.
        incomplete = len(self.reports)

        self.counts["INCOMPLETE"] += incomplete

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
            red=self.counts["FAIL"] > 0,
        )

        terminalreporter.write_line(
            f"Collection errors: {self.counts['COLLECTION_ERROR']}",
            red=self.counts["COLLECTION_ERROR"] > 0,
        )

        terminalreporter.write_line(
            f"Skipped: {self.counts['SKIP']}",
            yellow=self.counts["SKIP"] > 0,
        )

        terminalreporter.write_line(
            f"Expected failures: {self.counts['XFAIL']}",
            yellow=self.counts["XFAIL"] > 0,
        )

        terminalreporter.write_line(
            f"Unexpected passes: {self.counts['XPASS']}",
            yellow=self.counts["XPASS"] > 0,
        )

        terminalreporter.write_line(
            f"Incomplete: {self.counts['INCOMPLETE']}",
            yellow=self.counts["INCOMPLETE"] > 0,
        )

        if incomplete:
            terminalreporter.write_line(
                "\nTests without completed teardown:",
                yellow=True,
            )

            for nodeid in sorted(self.reports):
                terminalreporter.write_line(
                    f"  - {nodeid}",
                    yellow=True,
                )

        terminalreporter.write_sep("-")

        terminalreporter.write_line(
            f"Pytest exit status: {int(exitstatus)}",
            green=exitstatus == 0,
            red=exitstatus != 0,
            bold=True,
        )

        if exitstatus == 0:
            terminalreporter.write_line(
                "[SUCCESS] Pytest completed successfully.",
                green=True,
                bold=True,
            )

        else:
            terminalreporter.write_line(
                "[FAILURE] Pytest reported an unsuccessful "
                "execution. Review the diagnostics above.",
                red=True,
                bold=True,
            )

        terminalreporter.write_sep("=")


# ============================================================
# REGISTER REPORTER AFTER PYTEST CONFIGURATION
# ============================================================


def pytest_sessionstart(session):
    """
    Register the reporter after pytest configuration.

    Only the terminal-owning process registers the reporter.
    Parallel pytest-xdist workers must not print duplicate
    regression summaries.
    """

    config = session.config

    if hasattr(config, "workerinput"):
        return

    terminal = config.pluginmanager.get_plugin("terminalreporter")

    if terminal is None:
        return

    plugin_name = "lx-ai-contract-reporter"

    if config.pluginmanager.has_plugin(plugin_name):
        return

    config.pluginmanager.register(
        LXAITestReporter(terminal),
        plugin_name,
    )

    terminal.write_sep(
        "=",
        "LX-AI REGRESSION TEST ENVIRONMENT",
        bold=True,
    )

    terminal.write_line(
        f"[CONFIG] Django settings: {os.environ['DJANGO_SETTINGS_MODULE']}",
        cyan=True,
    )

    terminal.write_line(
        f"[CONFIG] Requested database backend: {os.environ['DB_BACKEND']}",
        cyan=True,
    )

    terminal.write_line(
        "[CONFIG] Colour-coded test reporting enabled.",
        cyan=True,
    )

    terminal.write_sep("=")
