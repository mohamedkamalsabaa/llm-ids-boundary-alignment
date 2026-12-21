"""Exercise every notebook code cell and each action branch with mocked subprocesses."""
import unittest,json,os,sys,tempfile
from pathlib import Path
from unittest.mock import patch
from common import ROOT
from stage import command,STAGES,SMOKES
class NotebookTests(unittest.TestCase):
 def test_all_cells_and_actions(self):
  cells=[x for x in json.loads((ROOT/'Run_Final_RTX4090.ipynb').read_text())['cells'] if x['cell_type']=='code'];self.assertEqual(len(cells),6);src=[''.join(c['source']) for c in cells];ns={};old=os.getcwd()
  try:
   os.chdir(ROOT)
   with patch('subprocess.run') as r:
    exec(compile(src[0],'cell1','exec'),ns);self.assertEqual(ns['ROOT'],ROOT)
    exec(compile(src[1],'cell2','exec'),ns);self.assertEqual(r.call_count,6)
    exec(compile(src[2],'cell3','exec'),ns);self.assertEqual(r.call_count,6)
    exec(compile(src[2].replace('CHECK_MODEL = False','CHECK_MODEL = True'),'cell3-enabled','exec'),ns);self.assertEqual(r.call_count,7);self.assertIn('check_model',r.call_args.args[0])
    exec(compile(src[3],'cell4','exec'),ns);self.assertFalse(ns['CONFIRM_PAID'])
    exec(compile(src[4],'cell5','exec'),ns);self.assertEqual(r.call_count,7)
    with tempfile.TemporaryDirectory() as d:
     ns['OUT']=Path(d);exec(compile(src[5],'cell6','exec'),ns);self.assertEqual(r.call_count,7)
     f=ns['OUT']/ns['SESSION']/'training/original/seed_7/DONE.json';f.parent.mkdir(parents=True);f.write_text('{}');(ns['OUT']/ns['SESSION']/'coverage.json').write_text('{}')
     exec(compile(src[5],'cell6-summary','exec'),ns);self.assertIn('summary',r.call_args.args[0])
    for action in STAGES:
     ns['ACTION']=action;ns['CONFIRM_PAID']=False
     with self.assertRaises(AssertionError):exec(compile(src[4],'cell5-denied','exec'),ns)
     ns['CONFIRM_PAID']=True;exec(compile(src[4],'cell5-approved','exec'),ns);self.assertIn(action,r.call_args.args[0]);self.assertIn('--confirm-paid',r.call_args.args[0])
  finally:os.chdir(old)
 def test_commands(self):
  for action in STAGES:
   with self.assertRaises(ValueError):command(action,'m','o','s',confirm=False)
   c=command(action,'m','o','s',max_runs=2,confirm=True);self.assertIn('--confirm-paid',c);self.assertIn('--resume',c)
   if action in SMOKES:self.assertIn('--smoke',c);self.assertEqual(c[c.index('--max-runs')+1],'1')
  with self.assertRaises(ValueError):command('pilot','m','o','s',max_runs=5,confirm=True)
  self.assertNotIn('--confirm-paid',command('check_model','m','o','s'))
  self.assertIn('--allow-version-drift',command('check_model','m','o','s',drift=True))
if __name__=='__main__':unittest.main(verbosity=2)
