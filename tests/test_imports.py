"""slac-measurements reaches EPICS only through slac-devices' devices and
accessors.

Scans the package's source rather than importing it: slac-timing and the old
slac_devices classes still load pyepics (through slac-tools' LazyPV).
"""

import ast
import pathlib
import unittest

import slac_measurements

_FORBIDDEN = ("epics", "p4p", "slac_devices._channel")


def _imports(path):
    for n in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(n, ast.Import):
            yield from (a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            yield n.module
            yield from (n.module + "." + a.name for a in n.names)


def _forbidden(name):
    return any(name == f or name.startswith(f + ".") for f in _FORBIDDEN)


class ImportTests(unittest.TestCase):
    def test_no_direct_epics_imports(self):
        r = pathlib.Path(slac_measurements.__file__).parent
        self.assertEqual(
            [
                f"{p.relative_to(r)}: {i}"
                for p in sorted(r.rglob("*.py"))
                for i in _imports(p)
                if _forbidden(i)
            ],
            [],
        )
