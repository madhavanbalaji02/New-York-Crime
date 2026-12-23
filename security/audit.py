"""pip-audit with a short list of exact, expiring exceptions (audit_exceptions.toml).

    python3 security/audit.py validate
    python3 security/audit.py run --set airflow -r /tmp/req.txt --allow lightgbm:CVE-2026-92786

`run` audits the requirements with nothing ignored, then fails on every finding except those
that match an active exception on package, installed version, CVE and dependency set. (pip-audit's
own --ignore-vuln would ignore the ID for any package.) Dependency sets without an exception
(the API, the chat service) do not use this script: CI runs plain pip-audit on them.

Standard library only. Only `run` needs the network, for pip-audit itself.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REGISTRY = Path(__file__).with_name("audit_exceptions.toml")
PIP_AUDIT = ["uvx", "pip-audit@2.10.1", "--disable-pip", "--no-deps", "--progress-spinner", "off"]

# What the registry may contain. A new or wider exception needs a change here as well.
APPROVED = {
    ("lightgbm", "CVE-2026-92786"): {"backend-training", "backend-all", "airflow"},
    ("pillow", "CVE-2026-137940"): {"backend-training", "backend-all"},
}
TEXT_FIELDS = ("cve", "advisory", "advisory_url", "upstream_url", "package", "version", "owner",
               "justification", "reachability", "compensating_controls", "removal_condition")
DATE_FIELDS = ("created", "next_review", "expires")
FIELDS = {*TEXT_FIELDS, *DATE_FIELDS, "dependency_sets"}
MAX_DAYS = 45  # from created to expires


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def load(path: Path = REGISTRY) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def registry_problems(registry: dict, today: dt.date) -> list[str]:
    """Everything wrong with the registry itself. Empty when it may be used."""
    if set(registry) - {"schema", "exception"} or registry.get("schema") != 1:
        return ["the registry must hold only schema = 1 and [[exception]] entries"]
    entries = registry.get("exception", [])
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        return ["exception must be a list of [[exception]] tables"]
    problems, seen = [], set()
    for i, e in enumerate(entries):
        name = f"exception {i + 1} ({e.get('package')}, {e.get('cve')})"
        bad = [f"{name}: missing field {f}" for f in sorted(FIELDS - set(e))]
        bad += [f"{name}: unknown field {f}" for f in sorted(set(e) - FIELDS)]
        bad += [f"{name}: {f} must be non-empty text" for f in TEXT_FIELDS
                if f in e and not (isinstance(e[f], str) and e[f].strip())]
        bad += [f"{name}: {f} must be a date" for f in DATE_FIELDS
                if f in e and type(e[f]) is not dt.date]
        sets = e.get("dependency_sets", [])
        if not (isinstance(sets, list) and sets and all(isinstance(s, str) for s in sets)):
            bad.append(f"{name}: dependency_sets must be a non-empty list of names")
        problems += bad
        if bad:
            continue
        pair = (e["package"], e["cve"])
        if pair in seen:
            problems.append(f"{name}: listed twice")
        seen.add(pair)
        if pair not in APPROVED:
            problems.append(f"{name}: not an approved package and CVE pair")
        elif extra := set(sets) - APPROVED[pair]:
            problems.append(f"{name}: not approved for {', '.join(sorted(extra))}")
        if not re.fullmatch(r"[0-9][0-9A-Za-z.]*", e["version"]):
            problems.append(f"{name}: version must be one exact version")
        for f in ("advisory_url", "upstream_url"):
            if not e[f].startswith("https://"):
                problems.append(f"{name}: {f} must be an https link")
        if not e["created"] <= e["next_review"] <= e["expires"]:
            problems.append(f"{name}: dates must run created, next_review, expires")
        if e["created"] > today:
            problems.append(f"{name}: created is in the future")
        if (e["expires"] - e["created"]).days > MAX_DAYS:
            problems.append(f"{name}: lasts longer than {MAX_DAYS} days")
        if today > e["expires"]:
            problems.append(f"{name}: expired on {e['expires']}")
    return problems


def installed_versions(requirements: str) -> dict[str, set[str]]:
    """Package -> pinned versions, from `uv export` output."""
    out: dict[str, set[str]] = {}
    for line in requirements.splitlines():
        if m := re.match(r"([A-Za-z0-9][\w.-]*)(?:\[[^\]]*\])?==([^\s;]+)", line):
            out.setdefault(normalize(m[1]), set()).add(m[2])
    return out


def scope_problems(entries: list[dict], dep_set: str, allowed: list[str],
                   installed: dict[str, set[str]]) -> list[str]:
    """The --allow arguments must be exactly this set's exceptions, and each must still apply."""
    if not any(dep_set in sets for sets in APPROVED.values()):
        return [f"{dep_set}: no exception is approved for this dependency set"]
    want = {f"{e['package']}:{e['cve']}" for e in entries if dep_set in e["dependency_sets"]}
    problems = [f"{dep_set}: {a} is not a registered exception for this set"
                for a in sorted(set(allowed) - want)]
    problems += [f"{dep_set}: {w} is registered for this set but not passed with --allow"
                 for w in sorted(want - set(allowed))]
    for e in entries:
        if dep_set not in e["dependency_sets"]:
            continue
        have = installed.get(e["package"], set())
        if not have:
            problems.append(f"{dep_set}: {e['package']} is not installed; remove its exception")
        elif have != {e["version"]}:
            problems.append(f"{dep_set}: {e['package']} is {', '.join(sorted(have))}, not "
                            f"{e['version']}; remove or re-review its exception")
    return problems


def finding_problems(report: dict, entries: list[dict]) -> tuple[list[str], list[str]]:
    """(problems, accepted findings) for one audit report and its set's exceptions."""
    problems, accepted, used = [], [], set()
    for dep in report["dependencies"]:
        for v in dep.get("vulns", []):
            ids = {v["id"], *v.get("aliases", [])}
            cves = {i for i in ids if i.startswith("CVE-")}
            what = f"{dep['name']} {dep['version']} {v['id']}"
            match = next((e for e in entries if e["package"] == normalize(dep["name"])
                          and e["version"] == dep["version"] and cves == {e["cve"]}), None)
            if match is None:
                fixed = ", ".join(v.get("fix_versions", [])) or "none"
                problems.append(f"vulnerability: {what} (fixed in: {fixed})")
                continue
            used.add(match["cve"])
            if v.get("fix_versions"):
                problems.append(f"{what}: fixed in {', '.join(v['fix_versions'])}; upgrade and "
                                "remove the exception")
            else:
                accepted.append(f"{what}, until {match['expires']}")
    problems += [f"{e['package']} {e['cve']}: no longer reported; remove the exception"
                 for e in entries if e["cve"] not in used]
    return problems, accepted


def pip_audit(requirements: Path) -> dict:
    """The unfiltered report. Anything but a clean, complete run is an error."""
    r = subprocess.run([*PIP_AUDIT, "--format", "json", "-r", str(requirements)],
                       capture_output=True, text=True, check=False)
    sys.stderr.write(r.stderr)
    try:
        report = json.loads(r.stdout)
        found = any(d.get("vulns") for d in report["dependencies"])
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise RuntimeError(f"pip-audit gave no usable report (exit {r.returncode})") from e
    if not report["dependencies"] or r.returncode != int(found):
        raise RuntimeError(f"pip-audit's exit code {r.returncode} does not fit its report")
    for d in report["dependencies"]:
        if d.get("skip_reason"):
            print(f"not audited: {d['name']}: {d['skip_reason']}")
    return report


def check_set(registry: dict, dep_set: str, requirements: str, allowed: list[str],
              today: dt.date, audit) -> tuple[list[str], list[str]]:
    """(problems, accepted). `audit` returns the report; called only if the exceptions are valid."""
    if problems := registry_problems(registry, today):
        return problems, []
    entries = registry.get("exception", [])
    if problems := scope_problems(entries, dep_set, allowed, installed_versions(requirements)):
        return problems, []
    return finding_problems(audit(), [e for e in entries if dep_set in e["dependency_sets"]])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("validate", help="check the registry only")
    run = sub.add_parser("run", help="audit one dependency set")
    run.add_argument("--set", required=True, dest="dep_set")
    run.add_argument("-r", "--requirements", required=True, type=Path)
    run.add_argument("--allow", action="append", default=[], metavar="PACKAGE:CVE")
    a = ap.parse_args(argv)

    today = dt.datetime.now(dt.UTC).date()
    try:
        registry = load()
        if a.command == "validate":
            problems, accepted = registry_problems(registry, today), []
        else:
            problems, accepted = check_set(registry, a.dep_set, a.requirements.read_text("utf-8"),
                                           a.allow, today, lambda: pip_audit(a.requirements))
    except (OSError, RuntimeError, tomllib.TOMLDecodeError) as e:
        problems, accepted, registry = [str(e)], [], {}
    for line in accepted:
        print(f"accepted by exception: {line}")
    if not problems:
        for e in registry.get("exception", []):
            if today >= e["next_review"]:
                print(f"::warning::{e['package']} {e['cve']}: review due since "
                      f"{e['next_review']}, expires {e['expires']}")
    for p in problems:
        print(f"::error::{p}")
    print("failed" if problems else "ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
