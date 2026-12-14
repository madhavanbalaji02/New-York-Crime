from datetime import UTC, date, datetime

from nyc_crime_backend import quality as q
from nyc_crime_backend.db.models import DataQualityCheck
from nyc_crime_backend.services.quality_service import latest_report

TODAY = date(2026, 12, 14)


def _fake_one(value):
    return lambda conn, sql, **params: value


def test_freshness_thresholds(monkeypatch):
    monkeypatch.setattr(q, "_one", _fake_one((date(2026, 9, 30),)))
    assert q.freshness(None, TODAY).status == "pass"  # 75 days: a normal quarter
    monkeypatch.setattr(q, "_one", _fake_one((date(2026, 7, 1),)))
    assert q.freshness(None, TODAY).status == "warn"
    monkeypatch.setattr(q, "_one", _fake_one((date(2026, 1, 1),)))
    assert q.freshness(None, TODAY).status == "fail"


def test_short_newest_week_is_a_warning_with_advice(monkeypatch):
    monkeypatch.setattr(q, "_one", _fake_one((9_000, 10_700.0)))
    c = q.recent_tail(None, TODAY)
    assert c.status == "warn" and "later releases" in c.detail
    monkeypatch.setattr(q, "_one", _fake_one((10_500, 10_700.0)))
    assert q.recent_tail(None, TODAY).status == "pass"


def test_duplicates_fail_only_past_the_share(monkeypatch):
    monkeypatch.setattr(q, "_one", _fake_one((100_000, 0)))
    assert q.duplicates(None, TODAY).status == "pass"
    monkeypatch.setattr(q, "_one", _fake_one((100_000, 10)))
    assert q.duplicates(None, TODAY).status == "warn"
    monkeypatch.setattr(q, "_one", _fake_one((100_000, 1_000)))
    assert q.duplicates(None, TODAY).status == "fail"


def test_a_broken_check_is_reported_not_raised(monkeypatch):
    def boom(conn, today):
        raise RuntimeError("no such table")

    monkeypatch.setattr(q, "CHECKS", [boom])
    (result,) = q.run_checks(None, TODAY)
    assert result.status == "fail" and "no such table" in result.detail


async def test_report_returns_only_the_latest_run(sqlite_session):
    old, new = datetime(2026, 12, 1, tzinfo=UTC), datetime(2026, 12, 14, tzinfo=UTC)
    sqlite_session.add_all(
        [
            DataQualityCheck(
                run_at=old, name="freshness", label="x", status="fail", value=300, detail="old"
            ),
            DataQualityCheck(
                run_at=new,
                name="freshness",
                label="Newest data",
                status="pass",
                value=75,
                detail="new",
            ),
        ]
    )
    await sqlite_session.commit()
    report = await latest_report(sqlite_session)
    assert [c.detail for c in report.checks] == ["new"]


async def test_report_before_any_run(sqlite_session):
    report = await latest_report(sqlite_session)
    assert report.run_at is None and report.checks == []


class _Conn:
    """Answers to_regclass with `exists`; _one is patched separately."""

    def __init__(self, exists):
        self.exists = exists

    def execute(self, *args, **kwargs):
        exists = self.exists

        class R:
            def scalar(self):
                return "compstat_weekly" if exists else None

        return R()


def test_compstat_freshness(monkeypatch):
    assert q.compstat_fresh(_Conn(False), TODAY).status == "warn"  # fresh install: no table
    monkeypatch.setattr(q, "_one", _fake_one((date(2026, 12, 6),)))
    assert q.compstat_fresh(_Conn(True), TODAY).status == "pass"
    monkeypatch.setattr(q, "_one", _fake_one((date(2026, 11, 1),)))
    assert q.compstat_fresh(_Conn(True), TODAY).status == "warn"
