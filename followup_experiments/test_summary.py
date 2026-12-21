"""Actual CSV generation on synthetic predictions; not research data."""
import unittest,tempfile,sys,json
from pathlib import Path
from unittest.mock import patch
import pandas as pd,numpy as np
from common import atomic_json,save_npz,sha,metrics
import summarize
class SummaryTest(unittest.TestCase):
 def test_summary(self):
  with tempfile.TemporaryDirectory() as tmp:
   base=Path(tmp)/'s';y=np.array([1,1,0]);c=np.array([1,1,0]);g=np.array([0,0,1]);seen=np.zeros(3,bool);key='historical_full_0.02'
   shared=dict(environment={},base_sha256={},plan_sha256='mock',extension_sha256='mock',recipe={},package_sha256='mock')
   for arm,mode,p in [('original','training',np.array([0,0,0])),('group','training',c),('original','historical_adapter',c)]:
    d=base/('training' if mode=='training' else 'adapter_eval')/arm/'seed_7';d.mkdir(parents=True)
    cfg=dict(shared,mode=mode,arm=arm,seed=7);atomic_json(d/'metrics.json',dict(arm=arm,seed=7,clean=metrics(y,c,c,g,seen),attacks={key:metrics(y,c,p,g,seen)}));save_npz(d/'predictions.npz',test_pool_index=np.arange(3),y=y,clean_prediction=c,**{key+'_prediction':p});atomic_json(d/'DONE.json',dict(config=cfg,files={k:sha(d/k) for k in ['metrics.json','predictions.npz']}))
   with patch.object(sys,'argv',['summarize.py','--out',tmp,'--session','s']):summarize.main()
   f=pd.read_csv(base/'metrics_all.csv');self.assertEqual(set(f['mode']),{'training','historical_adapter'});pair=pd.read_csv(base/'paired_comparisons.csv');self.assertEqual(len(pair),1);self.assertEqual(pair.iloc[0].arm1_common_asr,0);self.assertEqual(pair.iloc[0].arm2_common_asr,1);self.assertFalse(json.loads((base/'coverage.json').read_text())['pilot_complete'])
if __name__=='__main__':unittest.main(verbosity=2)
