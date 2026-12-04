import hashlib
import sys
import tempfile
import unittest
import sqlite3
import subprocess
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'coursework/week02'))
from audit_protocol import validate_csv,validate_build,plan,validate_plan,validate_protocol,summarize_records
from audit_run import check_table
from verify_delivery import check_mentor_note

class AuditTests(unittest.TestCase):
    def sample(self,latency='4',error='0'):
        return 'trial,device_us,host_wall_us,process_max_abs\n0,'+latency+',20,'+error+'\n1,4,21,'+error+'\n'

    def test_accepts_finite_complete_data(self):
        self.assertEqual(len(validate_csv(self.sample(),'gpu',2)),2)

    def test_rejects_invalid_correctness_even_when_comparison_to_tolerance_would_pass(self):
        for error in ('nan','inf','-0.1','0.001'):
            with self.subTest(error=error),self.assertRaises(ValueError):validate_csv(self.sample(error=error),'gpu',2)

    def test_rejects_bad_clock(self):
        for value in ('nan','inf','0','-1'):
            with self.subTest(value=value),self.assertRaises(ValueError):validate_csv(self.sample(latency=value),'gpu',2)

    def test_rejects_duplicate_missing_and_extra_trials(self):
        for text in (self.sample().replace('\n1,','\n0,'),self.sample().splitlines()[0]+'\n',self.sample()+'2,4,20,0\n'):
            with self.assertRaises(ValueError):validate_csv(text,'gpu',2)

    def test_rejects_column_corruption(self):
        with self.assertRaises(ValueError):validate_csv(self.sample().replace('device_us','milliseconds'),'gpu',2)
        with self.assertRaises(ValueError):validate_csv(self.sample().replace('1,4,21,0','1,4,21'),'gpu',2)

    def test_rejects_stale_binary_before_execution(self):
        with tempfile.TemporaryDirectory() as folder:
            exe=Path(folder)/'test.exe';exe.write_bytes(b'changed binary')
            with self.assertRaisesRegex(ValueError,'executable differs'):
                validate_build(exe,{'binary_sha256':hashlib.sha256(b'original binary').hexdigest()})

    def test_design_requires_every_shape_mode_repeat_once(self):
        tasks=plan(10,42);validate_plan(tasks,10)
        for damaged in (tasks[:-1],tasks+[tasks[0]],[tasks[0],*tasks[0:-1]]):
            with self.assertRaises(ValueError):validate_plan(damaged,10)
        with self.assertRaises(ValueError):plan(3,42)

    def test_pair_interval_uses_processes_and_retains_regression(self):
        records=[dict(**task,us_p50=10 if task['mode']=='base' else 20,us_p95=30) for task in plan(2,42)]
        result=summarize_records(records,'cpu',2,42)
        for row in result:
            self.assertEqual(row['independent_pairs'],2)
            self.assertAlmostEqual(row['paired_geomean_speedup'],.5)
            self.assertAlmostEqual(row['paired_bootstrap95_low'],.5)
            self.assertAlmostEqual(row['paired_bootstrap95_high'],.5)

    def test_profile_checks_cannot_be_disabled_by_python_optimization(self):
        script=Path(__file__).resolve().parents[1]/'coursework/week02/check_profile.py'
        with tempfile.TemporaryDirectory() as folder:
            database=Path(folder)/'empty.sqlite'
            with sqlite3.connect(database) as db:
                db.execute('CREATE TABLE StringIds(id INTEGER, value TEXT)')
                db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER, end INTEGER, nameId INTEGER)')
            db.close()
            run=subprocess.run([sys.executable,'-O',str(script),str(database),'base',str(Path(folder)/'result.json')],capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn('Event/copy count mismatch',run.stderr)

    def test_rejects_protocol_metadata_that_would_rescale_or_misdescribe_cpu(self):
        config=dict(state='completed',kind='cpu',warmup=10,samples=50,batch_ops=1,repeats=10,seed=42,order=plan(10,42))
        validate_protocol(config)
        for key,value in [('batch_ops',64),('warmup',100),('samples',200),('kind','unknown'),('repeats',True),('seed',43)]:
            with self.subTest(key=key),self.assertRaises(ValueError):validate_protocol(dict(config,**{key:value}))

    def test_empty_or_unbalanced_design_is_rejected(self):
        for repeats in (0,-2,3,True):
            with self.subTest(repeats=repeats),self.assertRaises(ValueError):validate_plan([],repeats)

    def test_derived_table_is_checked_without_rewriting_it(self):
        expected=[dict(case='decode',samples=50,p50=0.9,p95=1.0)]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'summary.csv'
            def save(value):
                with path.open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(expected[0]));writer.writeheader();writer.writerow(value)
            save(expected[0]);before=path.read_bytes();check_table(path,expected)
            self.assertEqual(path.read_bytes(),before)
            for key,value in [('p50',.1),('p95',float('nan')),('samples',500),('case','tail')]:
                save(dict(expected[0],**{key:value}));before=path.read_bytes()
                with self.subTest(key=key),self.assertRaises(ValueError):check_table(path,expected)
                self.assertEqual(path.read_bytes(),before)

    def test_instructor_note_cannot_silently_keep_an_old_speedup(self):
        root=Path(__file__).resolve().parents[1]
        note=root/'reports/week02/IMPLEMENTATION.md'
        comparison=root/'reports/week02/audit/cpu/comparison.csv'
        check_mentor_note(note,comparison)
        with tempfile.TemporaryDirectory() as folder:
            changed=Path(folder)/'note.md'
            changed.write_text(note.read_text(encoding='utf-8').replace('1.000×','1.125×'),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'speedup differs'):check_mentor_note(changed,comparison)

if __name__=='__main__':unittest.main()
