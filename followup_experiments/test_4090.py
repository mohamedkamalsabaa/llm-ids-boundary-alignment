"""CPU-only tests of the 4090 policy and paid-run orchestration (mock GPU, no training)."""
import json, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import run
from common import ROOT, atomic_json, sha, SEEDS

class PolicyTests(unittest.TestCase):
    def test_gpu_policy(self):
        mem=24*1024**3
        for name in ['NVIDIA GeForce RTX 4090','NVIDIA RTX 4090','RTX 4090']:
            run.check_gpu_identity(name,(8,9),mem,1)
        for args in [('NVIDIA GeForce RTX 5090',(12,0),32*1024**3,1),('RTX 4090 Laptop GPU',(8,9),16*1024**3,1),('RTX 4090 D',(8,9),mem,1),('RTX 4090',(8,9),mem,2),('RTX 4090',(8,9),20*1024**3,1),('RTX 4090',(8,6),mem,1)]:
            with self.subTest(args=args),self.assertRaises(RuntimeError): run.check_gpu_identity(*args)

    def test_fixed_schedule(self):
        self.assertEqual(run.schedule('original',run.PILOT_SEEDS,True),[('original',7),('group',7),('original',999),('group',999)])
        self.assertEqual(len(run.schedule('original',SEEDS,True)),20)
        self.assertEqual(len(set(run.schedule('original',SEEDS,True))),20)

    def test_smoke_and_pilot_resume_and_environment(self):
        report=json.loads((ROOT/'prepared/plan.json').read_text())
        base={'model.safetensors':'mock-only'}
        env={'gpu':'NVIDIA GeForce RTX 4090','driver':'mock','gpu_uuid':'mock-1'}
        calls=[]
        gpu=SimpleNamespace(name='NVIDIA GeForce RTX 4090',total_memory=24*1024**3)
        cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,get_device_properties=lambda _:gpu,get_device_capability=lambda _:(8,9),reset_peak_memory_stats=lambda _:None)
        torch=SimpleNamespace(cuda=cuda,version=SimpleNamespace(cuda='12.8'))
        def fake_one(a,z,y,seed,config,path):
            calls.append((a.arm,seed,a.smoke))
            path.mkdir(parents=True,exist_ok=True)
            atomic_json(path/'config.json',config)
            if a.smoke:
                atomic_json(path/'smoke_result.json',{'status':'PASS','optimizer_steps':1,'attempted_steps':1,'skipped_steps':0,'verified_parameter_update':True,'research_result':False})
                filenames=['config.json','smoke_result.json']
            else:
                atomic_json(path/'mock_only.json',{'not_real_training':True})
                filenames=['config.json','mock_only.json']
            atomic_json(path/'DONE.json',{'config':config,'files':{f:sha(path/f) for f in filenames}})
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,{'torch':torch}),patch('run.verify_package',return_value=report),patch('run.model_fingerprint',return_value=base),patch('run.verify_hf'),patch('run.verify_extension_hf'),patch('run.versions',return_value=run.HIST.copy()),patch('run.environment',side_effect=lambda _:dict(env)),patch('run.run_one',side_effect=fake_one),patch('run.load_plan',return_value={}):
            def invoke(*args):
                with patch.object(sys,'argv',['run.py','--model-dir','mock','--out',tmp,'--session','rtx4090','--confirm-paid','--resume',*args]): run.main()
            with self.assertRaisesRegex(RuntimeError,'verified --smoke'):
                invoke('--pilot','--max-runs','4','--ack-weak-surrogate')
            self.assertEqual(calls,[])
            invoke('--smoke');invoke('--smoke')
            self.assertEqual(calls,[('original',7,True)])
            with self.assertRaises(SystemExit):invoke('--pilot','--max-runs','5','--ack-weak-surrogate')
            with self.assertRaises(SystemExit):invoke('--pilot','--max-runs','4')
            with self.assertRaisesRegex(RuntimeError,'four-run pilot'):
                invoke('--paired','--seeds','all','--max-runs','2','--ack-weak-surrogate')
            invoke('--pilot','--max-runs','2','--ack-weak-surrogate')
            self.assertEqual(calls[1:],[('original',7,False),('group',7,False)])
            invoke('--pilot','--max-runs','4','--ack-weak-surrogate')
            self.assertEqual(calls[1:],[('original',7,False),('group',7,False),('original',999,False),('group',999,False)])
            invoke('--pilot','--max-runs','4','--ack-weak-surrogate')
            self.assertEqual(len(calls),5)
            # Different device or software environment cannot silently resume.
            env['driver']='changed'
            with self.assertRaisesRegex(RuntimeError,'environment/model/plan/package changed'):
                invoke('--pilot','--max-runs','4','--ack-weak-surrogate')
            env['driver']='mock'
            gpu.name='NVIDIA GeForce RTX 5090'
            with self.assertRaisesRegex(RuntimeError,'Expected RTX 4090'):
                invoke('--pilot','--max-runs','4','--ack-weak-surrogate')
            gpu.name='NVIDIA GeForce RTX 4090'
            (Path(tmp)/'rtx4090'/'smoke'/'original'/'seed_7'/'smoke_result.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'integrity failure'):
                invoke('--pilot','--max-runs','4','--ack-weak-surrogate')
            self.assertEqual(len(calls),5)
            self.assertFalse((Path(tmp)/'rtx4090'/'RUNNING.lock').exists())
            # Restore mock smoke evidence, then exercise specialized gates.
            (Path(tmp)/'rtx4090'/'smoke'/'original'/'seed_7'/'smoke_result.json').unlink()
            import shutil
            shutil.rmtree(Path(tmp)/'rtx4090'/'smoke'/'original'/'seed_7')
            invoke('--smoke')
            for arm in ['context512','fp16']:
                with self.assertRaisesRegex(RuntimeError,'verified --smoke'):
                    invoke('--arm',arm,'--seeds','7')
                invoke('--arm',arm,'--smoke')
                invoke('--arm',arm,'--seeds','7')
                self.assertEqual(calls[-2:],[(arm,7,True),(arm,7,False)])
                with self.assertRaisesRegex(RuntimeError,'Complete matching original seed'):
                    invoke('--arm',arm,'--seeds','42')
            self.assertFalse((Path(tmp)/'rtx4090'/'RUNNING.lock').exists())

    def test_same_test_inputs_for_original_and_group(self):
        from common import load_inputs
        z=run.load_plan();_,y,_,_=load_inputs()
        def fake(model,ids,mask):return np.column_stack([(ids[:,5]%2)==0,(ids[:,5]%2)==1]).astype(np.float32)
        with patch('run.predict',side_effect=fake):
            m1,a1=run.evaluate(None,z,y,'original');m2,a2=run.evaluate(None,z,y,'group')
        self.assertEqual(set(m1['attacks']),set(m2['attacks']));self.assertEqual(len(m1['attacks']),14)
        np.testing.assert_array_equal(a1['test_pool_index'],a2['test_pool_index']);np.testing.assert_array_equal(a1['y'],a2['y'])
        for k in m1['attacks']:np.testing.assert_array_equal(a1[k+'_logits'],a2[k+'_logits'])

if __name__=='__main__':unittest.main(verbosity=2)
