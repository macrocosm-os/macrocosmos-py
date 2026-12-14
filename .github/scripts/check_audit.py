"""Fail on any known vulnerability in pip-audit's JSON report (argv[1]), except
advisories listed for this Python (argv[2]) in known_advisories.json, by id.

pip-audit only checks the pins whose markers match the Python it runs on, so CI
runs it once per supported Python. A new advisory, even for a package already
listed, fails until it is reviewed and added.
"""

import json
import sys
from pathlib import Path

report, python = sys.argv[1], sys.argv[2]
known = json.loads((Path(__file__).parent / "known_advisories.json").read_text())
accepted = known.get(python, {})
failed = False
for dep in json.load(open(report))["dependencies"]:
    ok = set(accepted.get(dep["name"], []))
    for vuln in dep.get("vulns") or []:
        ids = {vuln["id"], *(vuln.get("aliases") or [])}
        is_known = bool(ids & ok)
        print(
            f"{'known' if is_known else 'NEW  '} {dep['name']}=={dep['version']} "
            f"{vuln['id']} fixed in {', '.join(vuln.get('fix_versions') or []) or 'nothing yet'}"
        )
        failed |= not is_known
if failed:
    sys.exit("known vulnerabilities in the locked dependencies (above)")
print(f"Python {python}: nothing new")
