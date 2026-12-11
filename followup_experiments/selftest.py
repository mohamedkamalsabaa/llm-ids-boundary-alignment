"""Independent structural/numerical tests. No CUDA or Transformers required."""
import unittest,json
import numpy as np
from common import *
from extension_utils import load_plan
class TestFollowup(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.z=np.load(ROOT/'prepared/plan.npz',allow_pickle=False);cls.X,cls.y,cls.names,cls.dev=load_inputs();cls.r=json.loads((ROOT/'prepared/plan.json').read_text());cls.g=group(cls.z['orig_ids'],cls.z['orig_mask']);cls.a=group(cls.z['alt_ids'],cls.z['alt_mask'])
 def test_exact_original_tokens(self):
  old=np.load(ROOT/'inputs/LLaMA-3.2-1B_test_tokens.npz');np.testing.assert_array_equal(self.z['orig_ids'][8000:],old['input_ids']);np.testing.assert_array_equal(self.z['orig_mask'][8000:],old['attention_mask'])
 def test_all_partitions(self):
  c=components(self.g,self.a);np.testing.assert_array_equal(c,self.z['component']);s=partition(c,self.y,self.dev);validate_splits(s,c,self.y,self.dev)
  for k,v in s.items():np.testing.assert_array_equal(v,self.z[k]);
  for g in [self.g,self.a]:
   for arm in ['group','device']:
    for x,y in [('train','val'),('train','test'),('val','test')]:self.assertFalse(set(g[s[arm+'_'+x]])&set(g[s[arm+'_'+y]]))
 def test_historical_group(self):
  f=np.load(ROOT/'inputs/a26_flip_sets.npz')['rf_seed11__vulnerable'];g=self.g;target=g[8000+f[0]];self.assertEqual(len(f),300);self.assertEqual(len(set(g[8000+f])),1);self.assertEqual(int((g[:6000]==target).sum()),816);self.assertEqual(int((g[6000:8000]==target).sum()),285);self.assertEqual(int((g[8000:]==target).sum()),300);self.assertEqual(int((g[self.z['group_train']]==target).sum()),0);self.assertGreater(int((g[self.z['matched_train']]==target).sum()),0)
 def test_archived_attack_bytes_and_tokens(self):
  o=np.load(ROOT/'inputs/reconstructed_attacks.npz');z=self.z
  for tag,key in [('historical_full','full_rf42'),('historical_window','window_rf11')]:
   for ss,kk in [('', '_adv'),('_ids','_llama_ids'),('_mask','_llama_attention')]:
    a=z[tag+'_0.01'+ss];b=o[key+kk];self.assertEqual(a.dtype,b.dtype);self.assertEqual(a.shape,b.shape);self.assertEqual(a.tobytes(),b.tobytes())
 def test_report(self):
  self.assertEqual(sha(ROOT/'prepared/plan.npz'),self.r['plan_sha256']);self.assertEqual(len(self.z['group_train']),5134);self.assertEqual(len(self.z['device_train']),5232);self.assertEqual(len(self.z['group_val']),1704);self.assertEqual(len(self.z['device_val']),1245)
  for k in ['group_full','group_window','device_full','device_window']:
   for e in EPS:self.assertFalse(self.r['rf'][k][f'{e:.2f}']['guard_pass'])
 def test_metric_known_case(self):
  y=np.array([1,1,1,1,0]);pc=np.array([1,1,1,0,0]);pa=np.array([0,1,0,0,1]);g=np.array([0,0,1,2,3]);r=metrics(y,pc,pa,g,np.array([True,True,False,False,False]));a=r['all'];self.assertEqual(a['clean_detected'],3);self.assertEqual(a['evaded'],2);self.assertAlmostEqual(a['row_asr'],2/3);self.assertAlmostEqual(a['group_any_asr'],1);self.assertAlmostEqual(a['group_mean_asr'],.75);self.assertEqual(a['groups_all_evasion'],1);self.assertAlmostEqual(a['benign_flip_rate'],1);self.assertIsNone(metrics(np.array([1]),np.array([0]),np.array([0]),np.array([0]),np.array([False]))['all']['row_asr'])
 def test_every_cached_batch(self):
  z=self.z
  for k in z.files:
   if k.endswith('_ids'):
    ids=z[k];m=z[k[:-4]+'_mask'];self.assertEqual(ids.shape,m.shape);self.assertEqual(ids.shape[1],128);self.assertTrue(np.isin(m,[0,1]).all());self.assertTrue((ids>=0).all() and (ids<128256).all());self.assertTrue((ids[m==0]==128009).all());self.assertTrue((np.diff(m,axis=1)<=0).all())
 def test_feature_order(self):
  self.assertEqual(set(self.z['alt_order']),set(range(40)));self.assertEqual(len(self.z['alt_order']),40);self.assertNotEqual(self.z['alt_order'].tolist(),list(range(40)))
 def test_evaluation_pipeline_with_fake_logits(self):
  # Tests routing, caching and metrics ONLY; no neural accuracy implied.
  from unittest.mock import patch
  from run import evaluate
  def fake(model,ids,mask):
   return np.column_stack([(ids[:,5]%2)==0,(ids[:,5]%2)==1]).astype(np.float32)
  with patch('run.predict',side_effect=fake):
   plan=load_plan()
   for arm in ARMS:
    m,a=evaluate(None,plan,self.y,arm);split=ARMS[arm];n=len(self.z[split+'_test']);self.assertEqual(len(a['clean_prediction']),n);self.assertEqual(m['clean']['all']['rows'],n)
    self.assertEqual(len(m['attacks']),6 if arm=='device' else 14)
    for k,v in m['attacks'].items():self.assertEqual(len(a[k+'_prediction']),n);self.assertEqual(v['all']['rows'],n)
if __name__=='__main__':unittest.main(verbosity=2)
