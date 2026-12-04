import hashlib
import sys
import tempfile
import unittest
import sqlite3
import subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'coursework/week02'))
from audit_protocol import validate_csv,validate_build,plan,validate_plan,summarize_records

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

if __name__=='__main__':unittest.main()
