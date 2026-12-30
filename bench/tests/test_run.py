"""Tests of the runner: a process that dies must not take the cases behind it along."""
import json
import os
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

import run  # noqa: E402

# A driver whose case "dies" kills the process, and whose case "late" kills it once its result is out.
DRIVER = '''#!%s
import json, os, sys
flag = lambda n: sys.argv[sys.argv.index(n) + 1]
for line in open(flag('--cases')):
    name = json.loads(line)['name']
    with open(flag('--progress'), 'a') as f:
        f.write(name + '\\n')
    if name == 'dies':
        os.abort()
    print(json.dumps({'name': name}), flush=True)
    if name == 'late':
        os.abort()
''' % sys.executable


class RunMatrix(unittest.TestCase):
    def run_cases(self, names, driver=DRIVER):
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, 'driver')
            with open(exe, 'w') as f:
                f.write(driver)
            os.chmod(exe, os.stat(exe).st_mode | stat.S_IXUSR)
            rows = run.run_matrix(exe, [{'name': n} for n in names], os.path.join(d, 'out.jsonl'),
                                  os.path.join(d, 'work'), shards=1)['rows']
        return [r['name'] for r in rows if 'crash' not in r], [r['name'] for r in rows if 'crash' in r]

    def test_death_in_a_case(self):
        self.assertEqual(self.run_cases(['a', 'dies', 'b', 'c']), (['a', 'b', 'c'], ['dies']))

    def test_death_between_cases(self):
        self.assertEqual(self.run_cases(['a', 'late', 'b', 'c']), (['a', 'late', 'b', 'c'], ['<after late>']))

    def test_death_after_the_last_case(self):
        self.assertEqual(self.run_cases(['a', 'late']), (['a', 'late'], ['<after late>']))

    def test_a_driver_that_cannot_start(self):
        ran, dead = self.run_cases(['a', 'b'], '#!%s\nraise SystemExit(3)\n' % sys.executable)
        self.assertEqual((ran, sorted(dead)), ([], ['<startup>', 'a', 'b']))


if __name__ == '__main__':
    unittest.main()
