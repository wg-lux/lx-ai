"""Readable per-test diagnostics, including under pytest-xdist."""


def pytest_report_teststatus(report, config):
    if report.when == "call" and not hasattr(report, "wasxfail"):
        if report.passed:
            return (
                "passed",
                ".",
                (
                    "PASS: " + report.nodeid,
                    {"green": True},
                ),
            )

        if report.failed:
            return (
                "failed",
                "F",
                (
                    "FAIL: " + report.nodeid,
                    {"red": True},
                ),
            )

    return None
