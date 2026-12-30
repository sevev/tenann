"""`bench.py check`: runs the matrix, and the unit tests under the sanitizers, on one version. Nothing is
compared with a base: compare.check_run judges the results by fixed rules."""
import datetime
import json
import os
import shutil
import time

import build
import compare
import env as envmod
import report
import run
import suites

# pass: (build flavor, OpenMP threads per builder, driver flags)
PASSES = {
    'omp1': ('rel', 1, []),
    'cache': ('rel', 1, ['--cache']),
    'omp4': ('rel', 4, []),
    'asan': ('asan_lib', 1, []),
    'asan_omp4': ('asan_lib', 4, []),
    'asan_concurrent': ('asan_lib', 4, ['--concurrent', '16']),
    'ut_asan': ('asan', None, None),
}


def load_expected():
    """{case: part of the message its build throws}"""
    return {name: g['text'] for g in suites.load('expected_exceptions.json')['groups'] for name in g['cases']}


class Check:
    def __init__(self, a, known, log):
        self.a, self.known, self.log = a, known, log
        self.passes = a.passes.split(',') if a.passes else list(PASSES)
        self.builder = build.Builder(a.cache_dir, a.thirdparty, jobs=a.jobs)
        self.src = build.Source(a.src or build.sh(['git', '-C', build.HERE, 'rev-parse', '--show-toplevel']), a.repo)
        stamp = '%s-%d' % (datetime.datetime.now().strftime('%Y%m%d-%H%M%S'), os.getpid())
        self.dir = os.path.join(a.out, '%s-%s-check' % (stamp, self.src.key))
        self.raw = os.path.join(self.dir, 'raw')
        self.work = os.path.join(a.work_dir, 'tenann-check-' + stamp)
        os.makedirs(self.raw)
        os.makedirs(self.work)
        cases = suites.expand_matrix()
        self.cases = {p: suites.concurrent_cases(cases) if p == 'asan_concurrent' else cases
                      for p in self.passes if p != 'ut_asan'}

    def matrix(self, name, driver):
        _, omp, flags = PASSES[name]
        env = dict(os.environ, OMP_NUM_THREADS=str(omp))
        if name.startswith('asan'):
            env.update(envmod.sanitizer_env(os.path.join(self.work, 'gcov')))
        shards = 1 if '--concurrent' in flags else max(1, self.a.cores // omp)
        files = os.path.join(self.work, 'vi_' + name)
        os.makedirs(files)
        return run.run_matrix(driver, self.cases[name], os.path.join(self.raw, 'matrix_%s.jsonl' % name),
                              os.path.join(self.work, 'matrix'), args=['--dir', files, '--omp', str(omp)] + flags,
                              shards=shards, timeout=300, env=env)

    def unit_tests(self):
        env = dict(os.environ, **envmod.sanitizer_env(os.path.join(self.work, 'gcov')))
        # Many tests start threads of their own, so on a large machine fewer processes than cores.
        res = run.run_ut_split(self.builder.test_binary(self.src, 'asan'), os.path.join(self.raw, 'ut_asan'),
                               os.path.join(self.work, 'ut'), max(self.a.cores // 4, min(self.a.cores, 4)), env)
        with open(os.path.join(self.raw, 'ut_asan.json'), 'w') as f:
            json.dump(res, f)

    def go(self):
        self.log('run dir %s' % self.dir)
        info = {'started': datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), 'host': envmod.host(),
                'src': self.src.describe(), 'passes': self.passes, 'features': [f[3] for f in build.FEATURES],
                'driver': None,
                'cases': {p: [c['name'] for c in cs] for p, cs in self.cases.items()}, 'seconds': {}}
        try:
            drivers = {}
            for flavor in sorted({PASSES[p][0] for p in self.passes}):
                t = time.time()
                self.builder.build(self.src, flavor)
                if flavor != 'asan':  # that one is for the unit tests
                    drivers[flavor] = self.builder.driver(self.src, flavor)
                    info['driver'] = build.driver_info(drivers[flavor])
                info['seconds']['build ' + flavor] = round(time.time() - t)
                self.builder.touch(self.src, flavor)
                self.log('built %s in %.0f s' % (flavor, time.time() - t))
            self.builder.prune()
            for p in self.passes:
                t = time.time()
                self.unit_tests() if p == 'ut_asan' else self.matrix(p, drivers[PASSES[p][0]])
                info['seconds'][p] = round(time.time() - t)
                self.log('%-16s %.0f s' % (p, time.time() - t))
        finally:
            with open(os.path.join(self.dir, 'env.json'), 'w') as f:
                json.dump(info, f, indent=1)
            shutil.rmtree(self.work, ignore_errors=True)
        if self.a.record_quality:
            record_quality(self.dir)
        return judge(self.dir, self.known, self.log)


def record_quality(run_dir):
    """Makes the answers of this run the ones later runs must not fall behind."""
    rows = compare.load_jsonl(os.path.join(run_dir, 'raw', 'matrix_omp1.jsonl'))
    doc = suites.load('expected_quality.json')
    doc['configs'] = compare.quality_means(rows)
    with open(os.path.join(suites.SUITES, 'expected_quality.json'), 'w') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')


def judge(run_dir, known, log):
    res = compare.check_run(run_dir, known, load_expected(), suites.load('expected_quality.json')['configs'])
    md = os.path.join(run_dir, 'summary.md')
    report.render_check(res, md)
    for i in res['findings']:
        if i['level'] == 'FAIL':
            log('FAIL %s %s: %s' % (i['area'], i['name'], i['what']))
    log('%s  %s' % (res['verdict'], md))
    return 1 if res['verdict'] == 'FAIL' else 0
