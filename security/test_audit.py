"""python3 -m unittest discover -s security   (no network: pip-audit is never run)"""

from __future__ import annotations

import copy
import datetime as dt
import re
import unittest
from pathlib import Path
from unittest import mock

import audit

DAY = dt.date(2026, 12, 23)
LGB, PIL = "lightgbm:CVE-2026-92786", "pillow:CVE-2026-137940"
TRAINING = "lightgbm==4.7.0\n    # via nyc-crime-backend\npillow==13.0.0\nnumpy==2.4.0\n"
ALLOW = {"backend-training": [LGB, PIL], "backend-all": [LGB, PIL], "airflow": [LGB]}


# The tests' own registry and approvals, so removing a real exception breaks no test here.
APPROVED = {("lightgbm", "CVE-2026-92786"): {"backend-training", "backend-all", "airflow"},
            ("pillow", "CVE-2026-137940"): {"backend-training", "backend-all"}}


def entry(package, version, cve, sets, review, expires):
    text = dict.fromkeys(audit.TEXT_FIELDS, "text")
    return text | {"package": package, "version": version, "cve": cve, "dependency_sets": sets,
                   "advisory_url": "https://example.org/a", "upstream_url": "https://example.org/u",
                   "created": DAY, "next_review": review, "expires": expires}


def vuln(vid, *aliases, fix=()):
    return {"id": vid, "aliases": list(aliases), "fix_versions": list(fix), "description": ""}


def report(**extra):
    """The two known findings, as pip-audit 2.10.1 reports them, plus `extra` packages."""
    deps = {"lightgbm": ("4.7.0", [vuln("CVE-2026-92786", "GHSA-fhjh-xqqj-cjf5")]),
            "pillow": ("13.0.0", [vuln("CVE-2026-137940", "GHSA-rr9w-vmjp-9cg9")]),
            "numpy": ("2.4.0", [])} | extra
    return {"dependencies": [{"name": n, "version": v, "vulns": x}
                             for n, (v, x) in deps.items()]}


class Case(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(audit, "APPROVED", APPROVED)
        patch.start()
        self.addCleanup(patch.stop)
        self.lgb = entry("lightgbm", "4.7.0", "CVE-2026-92786",
                         ["backend-training", "backend-all", "airflow"],
                         dt.date(2027, 1, 8), dt.date(2027, 1, 31))
        self.pil = entry("pillow", "13.0.0", "CVE-2026-137940",
                         ["backend-training", "backend-all"],
                         dt.date(2027, 1, 3), dt.date(2027, 1, 9))
        self.reg = {"schema": 1, "exception": [self.lgb, self.pil]}

    def check(self, dep_set="backend-training", req=TRAINING, allow=None, day=DAY, rep=None):
        return audit.check_set(self.reg, dep_set, req, ALLOW[dep_set] if allow is None else allow,
                               day, lambda: rep or report())

    def fails(self, text, **kw):
        problems, _ = self.check(**kw)
        self.assertTrue(any(text in p for p in problems), f"{text!r} not in {problems}")


class Accepted(Case):
    def test_only_the_two_known_findings(self):
        problems, accepted = self.check()
        self.assertEqual(problems, [])
        self.assertEqual(accepted, ["lightgbm 4.7.0 CVE-2026-92786, until 2027-01-31",
                                    "pillow 13.0.0 CVE-2026-137940, until 2027-01-09"])

    def test_the_last_day_works_and_the_next_does_not(self):
        self.assertEqual(self.check(day=dt.date(2027, 1, 9))[0], [])
        self.fails("pillow, CVE-2026-137940): expired", day=dt.date(2027, 1, 10))
        self.reg["exception"] = [self.lgb]
        only = {"req": "lightgbm==4.7.0\n", "dep_set": "airflow",
                "rep": {"dependencies": report()["dependencies"][:1]}}
        self.assertEqual(self.check(day=dt.date(2027, 1, 31), **only)[0], [])
        self.fails("lightgbm, CVE-2026-92786): expired", day=dt.date(2027, 2, 1), **only)


class Findings(Case):
    def test_an_unrelated_vulnerability_fails(self):
        self.fails("vulnerability: numpy 2.4.0 CVE-2099-1",
                   rep=report(numpy=("2.4.0", [vuln("CVE-2099-1")])))

    def test_another_vulnerability_in_an_excepted_package_fails(self):
        self.fails("vulnerability: pillow 13.0.0 CVE-2099-2", rep=report(pillow=(
            "13.0.0", [vuln("CVE-2026-137940"), vuln("CVE-2099-2")])))

    def test_the_same_cve_in_another_package_fails(self):
        for version in ("2.4.0", "4.7.0"):  # also at LightGBM's own version number
            self.fails(f"vulnerability: numpy {version} CVE-2026-92786",
                       rep=report(numpy=(version, [vuln("CVE-2026-92786")])))

    def test_another_version_in_the_report_fails(self):
        self.fails("vulnerability: pillow 12.3.0", rep=report(
            pillow=("12.3.0", [vuln("CVE-2026-137940")])))

    def test_a_finding_that_also_covers_another_cve_fails(self):
        self.fails("vulnerability: pillow", rep=report(pillow=(
            "13.0.0", [vuln("CVE-2026-137940", "CVE-2099-3")])))

    def test_removing_either_exception_brings_its_failure_back(self):
        for gone, kept, text in ((self.lgb, PIL, "lightgbm 4.7.0 CVE-2026-92786"),
                                 (self.pil, LGB, "pillow 13.0.0 CVE-2026-137940")):
            self.reg["exception"] = [e for e in (self.lgb, self.pil) if e is not gone]
            self.fails(f"vulnerability: {text}", allow=[kept])

    def test_a_published_fix_ends_the_exception(self):
        self.fails("fixed in 13.1.0; upgrade", rep=report(pillow=(
            "13.0.0", [vuln("CVE-2026-137940", fix=["13.1.0"])])))

    def test_an_exception_nothing_reports_fails(self):
        self.fails("pillow CVE-2026-137940: no longer reported", rep=report(pillow=("13.0.0", [])))


class Scope(Case):
    def test_an_unknown_exception_argument_fails(self):
        for bad in ("numpy:CVE-2099-1", "pillow", "*", "CVE-2026-92786", ""):
            self.fails("is not a registered exception", allow=[LGB, PIL, bad])

    def test_a_missing_argument_fails(self):
        self.fails("not passed with --allow", allow=[LGB])

    def test_an_unaffected_set_fails(self):
        for s in ("backend-api", "rag", "frontend", "*"):
            self.fails("no exception is approved", dep_set=s, allow=[LGB])
        self.fails("pillow:CVE-2026-137940 is not a registered exception", dep_set="airflow",
                   allow=[LGB, PIL])
        self.pil["dependency_sets"].append("airflow")
        self.fails("not approved for airflow")

    def test_a_package_no_longer_installed_fails(self):
        self.fails("pillow is not installed", req="lightgbm==4.7.0\n")

    def test_an_upgraded_package_fails(self):
        self.fails("pillow is 13.1.0, not 13.0.0", req=TRAINING.replace("13.0.0", "13.1.0"))


class Malformed(Case):
    """Each edit of a valid registry must be refused before any audit runs."""

    def test_every_field_is_required(self):
        for field in sorted(audit.FIELDS):
            reg = copy.deepcopy(self.reg)
            del reg["exception"][0][field]
            self.assertIn(f"missing field {field}", str(audit.registry_problems(reg, DAY)))

    def test_mutations(self):
        day = dt.date
        for field, value, text in (
                ("cve", "CVE-2026-137940", "not an approved"),    # the pair is swapped
                ("cve", "CVE-2026-*", "not an approved"),
                ("cve", "*", "not an approved"),
                ("package", "pillow", "not an approved"),
                ("package", "*", "not an approved"),
                ("version", "*", "one exact version"),
                ("version", "<=4.7.0", "one exact version"),
                ("dependency_sets", ["*"], "not approved for *"),
                ("dependency_sets", ["backend-api"], "not approved for backend-api"),
                ("dependency_sets", ["rag"], "not approved for rag"),
                ("dependency_sets", [], "non-empty list"),
                ("dependency_sets", "airflow", "non-empty list"),
                ("owner", " ", "non-empty text"),
                ("reachability", "", "non-empty text"),
                ("upstream_url", "http://x", "https link"),
                ("expires", "2027-01-31", "must be a date"),
                ("expires", day(2026, 12, 1), "dates must run"),
                ("expires", day(2030, 1, 1), "longer than 45 days"),
                ("next_review", day(2027, 2, 1), "dates must run"),
                ("created", day(2027, 1, 2), "in the future"),
                ("severity", "HIGH", "unknown field severity")):
            with self.subTest(field=field, value=value):
                reg = copy.deepcopy(self.reg)
                reg["exception"][0][field] = value
                self.assertIn(text, str(audit.registry_problems(reg, DAY)))

    def test_shape(self):
        self.assertIn("listed twice", str(audit.registry_problems(
            {"schema": 1, "exception": [self.lgb, self.lgb]}, DAY)))
        for reg in ({}, {"schema": 2}, {"schema": 1, "ignore": ["*"]},
                    {"schema": 1, "exception": ["*"]}):
            self.assertTrue(audit.registry_problems(reg, DAY), reg)

    def test_a_bad_registry_stops_before_the_audit(self):
        del self.lgb["owner"]
        problems, _ = audit.check_set(self.reg, "airflow", "", [LGB], DAY,
                                      lambda: self.fail("the audit ran"))
        self.assertTrue(problems)


class Repository(unittest.TestCase):
    """The real registry and workflow: CI passes exactly what the registry holds, and nothing
    bypasses this script. (Expiry is checked by `audit.py validate`, on the day CI runs.)"""

    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.ci = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.entries = audit.load().get("exception", [])

    def test_the_registry_is_valid_when_created(self):
        day = max((e["created"] for e in self.entries), default=DAY)
        self.assertEqual(audit.registry_problems(audit.load(), day), [])

    def test_arguments_match_the_registry(self):
        want = {}
        for e in self.entries:
            for s in e["dependency_sets"]:
                want.setdefault(s, []).append(f"{e['package']}:{e['cve']}")
        calls = {m[1]: re.findall(r"--allow (\S+)", m[2]) for m in re.finditer(
            r"security/audit\.py run --set (\S+) ((?:.*\\\n)*.*)", self.ci)}
        self.assertEqual(calls, want)

    def test_every_dependency_set_is_audited(self):
        """The API and chat service sets by plain pip-audit; the others by it or this script."""
        plain = re.findall(r"uvx (pip-audit@.*)", self.ci)
        for command in plain:
            self.assertRegex(command, re.escape(" ".join(audit.PIP_AUDIT[1:]))
                             + r"( -r /tmp/[a-z]+\.txt)+$")
        rag = self.ci[self.ci.index("\n  rag:\n"):self.ci.index("\n  frontend:\n")]
        self.assertIn("uvx pip-audit@", rag)
        self.assertNotIn("audit.py", rag)
        self.assertTrue(any("-r /tmp/api.txt" in c for c in plain))
        for name in ("training", "all", "req"):
            self.assertIn(f"-r /tmp/{name}.txt", self.ci)

    def test_nothing_is_ignored_or_made_optional(self):
        for bad in ("--ignore-vuln", "continue-on-error", "|| true"):
            self.assertNotIn(bad, self.ci)


if __name__ == "__main__":
    unittest.main()
