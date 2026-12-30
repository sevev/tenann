"""Tests of the rules behind `bench.py check`: every kind of problem has to end in FAIL.

  python3 -m unittest discover bench/tests
"""
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

import check  # noqa: E402
import compare  # noqa: E402
import run  # noqa: E402
import suites  # noqa: E402

GOOD = {'name': 'hnsw-flat.l2.a', 'build_exc': '', 'want_ntotal': 10, 'acct_final': 0, 'md5': 'x', 'readpath_mismatch': [],
        'probe': {'ntotal': 10, 'ids_ok': True, 'bad_nbrs': 0, 'trained': True},
        'paths': {'file': {'ann_hash': '1', 'range_hash': '2', 'f_ann_hash': '3', 'bad_ids': 0, 'dup_ids': 0}}}
EXPECTED = {'hnsw-flat.l2.nan.d4': 'NaN'}


def row(name='hnsw-flat.l2.a', **changes):
    r = copy.deepcopy(GOOD)
    r['name'] = name
    r.update(changes)
    return r


def verdict(rows, cases=None, reports=(), known=()):
    F = compare.Findings(list(known))
    compare.check_pass(F, 'matrix', cases or [r['name'] for r in rows], rows, list(reports), EXPECTED)
    return F.verdict(), F.items


class CheckPass(unittest.TestCase):
    def fails(self, *a, **kw):
        v, items = verdict(*a, **kw)
        self.assertEqual(v, 'FAIL', items)
        return items

    def test_clean_run_passes(self):
        self.assertEqual(verdict([row()]), ('PASS', []))

    def test_missing_case(self):
        self.fails([row()], cases=['hnsw-flat.l2.a', 'hnsw-flat.l2.b'])

    def test_no_results_at_all(self):
        self.fails([], cases=['hnsw-flat.l2.a'])

    def test_death_and_harness_exception(self):
        self.fails([{'name': 'hnsw-flat.l2.a', 'crash': 'exit -6'}])
        self.fails([{'name': 'hnsw-flat.l2.a', 'harness_exc': 'oops'}])

    def test_unexpected_build_exception(self):
        self.fails([{'name': 'hnsw-flat.l2.a', 'build_exc': 'NaN found'}])

    def test_expected_build_exception(self):
        self.assertEqual(verdict([{'name': 'hnsw-flat.l2.nan.d4', 'build_exc': 'NaN found', 'acct_final': 0}])[0],
                         'PASS')

    def test_expected_exception_with_another_message(self):
        self.fails([{'name': 'hnsw-flat.l2.nan.d4', 'build_exc': 'out of range'}])

    def test_expected_exception_that_is_gone(self):
        self.fails([row('hnsw-flat.l2.nan.d4')])

    def test_invariants(self):
        self.fails([row(want_ntotal=11)])
        self.fails([row(acct_final=8)])
        self.fails([row(readpath_mismatch=['supplied'])])
        for key in ('bad_ids', 'dup_ids', 'unsorted', 'filter_viol', 'range_viol', 'f_filter_viol'):
            r = row()
            r['paths']['file'][key] = 1
            self.fails([r])
        r = row()
        r['paths']['file']['read_exc'] = 'cannot read'
        self.fails([r])

    def test_build_without_the_accountant(self):
        r = row()
        del r['acct_final']
        self.fails([r])
        r['name'] = 'hnsw-flat.l2.noacct'
        self.assertEqual(verdict([r])[0], 'PASS')

    def test_sanitizer_report(self):
        rep = {'name': 'hnsw-flat.l2.a', 'path': 'file', 'report': ['a.cc:1:2: runtime error: index 5 out of bounds'],
               'signature': 'a.cc: index 5 out of bounds'}
        self.fails([row()], reports=[rep])
        known = [{'id': 'k', 'kind': 'sanitizer', 'text': r'a\.cc.*out of bounds', 'reason': 'test'}]
        v, items = verdict([row()], reports=[rep], known=known)
        self.assertEqual((v, items[0]['level']), ('PASS', 'KNOWN'))


class KnownIssues(unittest.TestCase):
    def test_matrix_covers_its_passes_and_ut_only_itself(self):
        F = compare.Findings([{'id': 'm', 'area': 'matrix'}])
        self.assertEqual([F.match_known(a, 'sanitizer', 'x', '') for a in ('matrix', 'matrix-asan', 'ut')], ['m', 'm', None])
        F = compare.Findings([{'id': 'u', 'area': 'ut'}])
        self.assertEqual([F.match_known(a, 'test', 'x', '') for a in ('ut', 'ut-asan')], ['u', None])


class CheckQuality(unittest.TestCase):
    @staticmethod
    def rows(recall=0.9, score=0.01, n=compare.QUALITY_MIN_CASES):
        path = {'recall': recall, 'f_recall': 0.9, 'range_recall': 0.9, 'range_prec': 0.9, 'self_hits': 29,
                'self_asked': 30, 'score_abs': score}
        return [row('hnsw-flat.l2.%d' % i, quality=True, paths={'file': dict(path)}) for i in range(n)]

    def verdict(self, rows):
        F = compare.Findings([])
        compare.check_quality(F, 'matrix', rows, compare.quality_means(self.rows()))
        return F.verdict()

    def test_same_and_better_pass(self):
        self.assertEqual(self.verdict(self.rows()), 'PASS')
        self.assertEqual(self.verdict(self.rows(recall=1.0, score=0)), 'PASS')
        self.assertEqual(self.verdict(self.rows(recall=0.88)), 'PASS')

    def test_lower_recall_fails(self):
        self.assertEqual(self.verdict(self.rows(recall=0.86)), 'FAIL')

    def test_wrong_scores_fail(self):
        self.assertEqual(self.verdict(self.rows(score=0.05)), 'FAIL')

    def test_nothing_to_judge_fails(self):
        self.assertEqual(self.verdict([]), 'FAIL')

    def test_small_groups_are_left_out(self):
        self.assertEqual(compare.quality_means(self.rows(n=compare.QUALITY_MIN_CASES - 1)), {})


class CheckRun(unittest.TestCase):
    def test_expected_exceptions_name_real_cases(self):
        self.assertLessEqual(set(check.load_expected()), {c['name'] for c in suites.expand_matrix()})

    def test_a_missing_feature_fails(self):
        F = compare.Findings([])
        compare.check_features(F, ['allocate_for_read'], ['allocate_for_read', 'zero_copy'])
        self.assertEqual(F.verdict(), 'FAIL')

    def test_cached_index_that_differs(self):
        other = row()
        other['paths'] = {'cache': dict(other['paths']['file'], ann_hash='9')}
        self.assertTrue(compare.cache_mismatches([row()], [other]))

    def test_unit_tests(self):
        def ut(**kw):
            F = compare.Findings([])
            compare.check_ut(F, 'ut-asan', dict({'failed': [], 'sanitizer': [], 'exit': 0, 'tests': 5}, **kw), None)
            return F.verdict()
        self.assertEqual(ut(), 'PASS')
        self.assertEqual(ut(failed=['A.B']), 'FAIL')
        self.assertEqual(ut(exit=-11), 'FAIL')
        self.assertEqual(ut(tests=0), 'FAIL')
        self.assertEqual(ut(tests=4, listed=5), 'FAIL')

    def test_dead_unit_tests_fail_beside_a_known_report(self):
        rep = {'name': 'A.B', 'path': '', 'report': ['a.cc:1:2: runtime error: x'], 'signature': 'a.cc: x'}
        known = [{'id': 'k', 'kind': 'sanitizer', 'text': 'a.cc', 'reason': 'test'}]
        for code, want in ((1, 'PASS'), (-6, 'FAIL'), ('timeout', 'FAIL')):
            F = compare.Findings(known)
            compare.check_ut(F, 'ut-asan', {'failed': [], 'sanitizer': [rep], 'exit': code, 'tests': 5}, None)
            self.assertEqual(F.verdict(), want, code)

    def test_worst_exit(self):
        self.assertEqual(run._worst_exit([0, 1, -6]), -6)
        self.assertEqual(run._worst_exit([0, 1, 'timeout', -6]), 'timeout')
        self.assertEqual(run._worst_exit([0, 1, 0]), 1)
        self.assertEqual(run._worst_exit([0, 0]), 0)

    def test_unit_test_log(self):
        log = """[ RUN      ] A.B
[       OK ] A.B (3 ms)
[ RUN      ] Levels/C.D/1
x.cc:5: Failure
[  FAILED  ] Levels/C.D/1, where GetParam() = 4-byte object <01-00 00-00> (7 ms)
[ RUN      ] E.F
[  FAILED  ] E.F (1 ms)
[  FAILED  ] 2 tests, listed below:
[  FAILED  ] Levels/C.D/1, where GetParam() = 4-byte object <01-00 00-00>
[  FAILED  ] E.F
""".splitlines()
        res = run.parse_ut_log(log, 1)
        self.assertEqual((res['failed'], res['tests']), (['E.F', 'Levels/C.D/1'], 3))


if __name__ == '__main__':
    unittest.main()
