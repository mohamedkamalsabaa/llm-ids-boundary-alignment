"""CPU numerical tests and mocked model-dispatch tests. No real GPU training."""
import unittest,json,sys
from unittest.mock import patch
from types import SimpleNamespace
from common import *
from extension_utils import *
import run
class ExtensionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.z=load_plan();cls.X,cls.y,_,_=load_inputs();cls.te=cls.z['original_test'];cls.ix=np.load(ROOT/'inputs/a26_flip_sets.npz',allow_pickle=False)['rf_seed11__vulnerable']
 def test_long_inputs(self):
  z=self.z;np.testing.assert_array_equal(z['long_ids'][:,:128],z['orig_ids']);np.testing.assert_array_equal(z['long_mask'][:,:128],z['orig_mask']);g=group(z['long_ids'],z['long_mask']);self.assertEqual(len(np.unique(g[self.te])),1700);self.assertEqual(len(np.unique(g[self.te[self.ix]])),1);self.assertFalse(set(g[z['group_train']])&set(g[self.te]));self.assertEqual(z['long_ids'].shape,(10000,512));self.assertTrue(np.all(z['long_ids'][z['long_mask']==0]==128009))
 def test_all_extension_batches(self):
  z=self.z
  for key in z:
   if key.endswith('_long_ids'):
    short=key.replace('_long_ids','_ids');np.testing.assert_array_equal(z[key][:,:128],z[short]);np.testing.assert_array_equal(z[key.replace('_ids','_mask')][:,:128],z[short.replace('_ids','_mask')]);self.assertEqual(z[key].shape[1],512)
 def test_epsilon_002(self):
  z=self.z;report=json.loads((ROOT/'prepared/extension.json').read_text())
  for tag in ['historical_full','historical_window']:
   k=tag+'_0.02';self.assertEqual(z[k].shape,(2000,115));self.assertEqual(report[tag]['evaded'],300);self.assertAlmostEqual(report[tag]['asr'],300/998);self.assertTrue(np.any(z[k]!=z[tag+'_0.01']));self.assertEqual(len(np.unique(group(z[k+'_ids'][self.ix],z[k+'_mask'][self.ix]))),1)
 def test_adapter_bytes(self):
  for seed,h in run.ADAPTER_HASHES.items():
   p=ROOT/'historical_adapters'/f'seed_{seed}';self.assertEqual(sha(p/'adapter_model.safetensors'),h);cfg=json.loads((p/'adapter_config.json').read_text());self.assertEqual(cfg['r'],16);self.assertIn('1b-instruct',cfg['base_model_name_or_path'])
 def test_arm_dispatch(self):
  self.assertEqual(arm_recipe('context512'),{'max_length':512,'base_precision':'nf4'});self.assertEqual(arm_recipe('fp16'),{'max_length':128,'base_precision':'fp16'});self.assertEqual(ARMS['context512'],'original');self.assertEqual(ARMS['fp16'],'original');self.assertEqual(reference_eps('historical_full'),[.01,.02,.05,.10]);self.assertEqual(reference_eps('group_full'),[.01,.05,.10])
 def test_cluster_metrics_and_length(self):
  lengths=[]
  def fake(model,i,m):
   lengths.append(i.shape[1]);return np.column_stack((np.zeros(len(i)),np.ones(len(i))))
  with patch('run.predict',side_effect=fake):
   r,a=run.evaluate(None,self.z,self.y,'context512');self.assertEqual(set(lengths),{512});self.assertEqual(len(r['attacks']),14);self.assertEqual(r['clean']['historical_cluster']['rows'],300);self.assertEqual(r['attacks']['historical_full_0.02']['historical_cluster']['changed_effective_inputs'],300);self.assertEqual(r['attacks']['group_full_0.01']['historical_cluster']['changed_effective_inputs'],0);self.assertEqual(r['clean']['historical_cluster']['clean_malicious_recall'],1.)
 def test_smoke_warmup_not_research(self):
  import ast
  tree=ast.parse((ROOT/'run.py').read_text());kw=[x for x in ast.walk(tree) if isinstance(x,ast.Call) and getattr(x.func,'id',None)=='TrainingArguments'][0].keywords;args={k.arg:k.value for k in kw};self.assertEqual(ast.unparse(args['warmup_steps']),'0 if a.smoke else 17');self.assertEqual(ast.unparse(args['max_steps']),'SMOKE_MAX_ATTEMPTS if a.smoke else -1')
 def test_amp_guard(self):
  from types import SimpleNamespace as S
  fake= S(TrainerCallback=object)
  with patch.dict(sys.modules,{'transformers':fake}):
   for smoke,seq,expected in [(True,[True,True,False],(3,1,2,True,False)),(True,[True]*16,(16,0,16,True,True)),(False,[True,False,False],(3,2,1,False,False)),(False,[True]*16,(16,0,16,True,True))]:
    acc=S(scaler=S(get_scale=lambda:1024.),optimizer_step_was_skipped=False);guard=run.make_step_guard(S(accelerator=acc),smoke);control=S(should_training_stop=False)
    for i,skip in enumerate(seq):
     guard.on_step_begin(None,S(global_step=i),control);acc.optimizer_step_was_skipped=skip;guard.on_step_end(None,S(global_step=i+1),control)
     if control.should_training_stop:break
    self.assertEqual((guard.attempted,guard.successful,guard.skipped,control.should_training_stop,guard.aborted),expected)
 def test_amp_guard_scale_backoff_regression(self):
  # Exact observed failure: flag False, scaler halves, no update.
  from types import SimpleNamespace as S
  cases=[(True,[(False,32768.),(False,16384.),(False,16384.)],(3,1,2,True,False)),(True,[(False,65536./2**i) for i in range(1,17)],(16,0,16,True,True)),(False,[(False,32768.),(False,32768.),(False,65536.)],(3,2,1,False,False)),(True,[(True,65536.),(False,131072.)],(2,1,1,True,False))]
  with patch.dict(sys.modules,{'transformers':S(TrainerCallback=object)}):
   for smoke,seq,expected in cases:
    value=[65536.];acc=S(scaler=S(get_scale=lambda:value[0]),optimizer_step_was_skipped=False);guard=run.make_step_guard(S(accelerator=acc),smoke);control=S(should_training_stop=False)
    for i,(flag,scale) in enumerate(seq):
     guard.on_step_begin(None,S(global_step=i),control);acc.optimizer_step_was_skipped=flag;value[0]=scale;guard.on_step_end(None,S(global_step=i+1),control)
     if i==0:self.assertEqual(guard.successful,0);self.assertFalse(control.should_training_stop)
     if control.should_training_stop:break
    self.assertEqual((guard.attempted,guard.successful,guard.skipped,control.should_training_stop,guard.aborted),expected)
    self.assertTrue(guard.trace[0]['skipped'])
    self.assertEqual(guard.trace[0]['scale_backoff'],seq[0][1]<65536.)
if __name__=='__main__':unittest.main(verbosity=2)
