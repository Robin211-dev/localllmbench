from llmbench.sandbox import sandbox_available


def test_sandbox_available_reports_detail():
    ok, detail = sandbox_available()
    assert isinstance(ok, bool) and isinstance(detail, str) and detail
