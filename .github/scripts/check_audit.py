"""Fail on any known vulnerability in pip-audit's JSON report (argv[1]), except
in packages listed for this Python in KNOWN (argv[2] is the Python version).

pip-audit only checks the pins whose markers match the Python it runs on, so CI
runs it once per supported Python.
"""

import json
import sys

# Advisories with no fix for that Python. Python 3.10: filelock's fixes start
# at 4.2.1, which needs 3.11. They need another local user with write access to
# the lock directory; the SDK uses filelock only through huggingface-hub's cache.
KNOWN = {"3.10": {"filelock"}}

report, python = sys.argv[1], sys.argv[2]
allowed = KNOWN.get(python, set())
failed = False
for dep in json.load(open(report))["dependencies"]:
    for vuln in dep.get("vulns") or []:
        known = dep["name"] in allowed
        print(
            f"{'known' if known else 'NEW  '} {dep['name']}=={dep['version']} "
            f"{vuln['id']} fixed in {', '.join(vuln.get('fix_versions') or []) or 'nothing yet'}"
        )
        failed |= not known
if failed:
    sys.exit("known vulnerabilities in the locked dependencies (above)")
print(f"Python {python}: nothing new")
