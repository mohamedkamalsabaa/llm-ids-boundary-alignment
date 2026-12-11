"""RTX 4090 controlled follow-up. Explicit opt-in, offline research benchmark only."""
import sys, argparse,gc,re,importlib.metadata as md,os,platform,random,shutil,subprocess,time
from pathlib import Path
from common import *
from prepare import verify_hf
from extension_utils import load_plan, verify_extension_hf, reference_eps, representation_key, arm_recipe
HIST={'torch':'2.8.0','transformers':'5.17.0','peft':'0.21.0','bitsandbytes':'0.50.2','tokenizers':'0.23.3'}
RECIPE=dict(epochs=3,batch_size=8,gradient_accumulation_steps=4,learning_rate=2e-4,weight_decay=.01,max_grad_norm=.3,warmup_steps=17,logging_steps=30,dataloader_num_workers=2,rank=16,alpha=32,dropout=.05,compute_dtype='float16',double_quant=True,quant_type='nf4',targets=['q_proj','v_proj','k_proj','o_proj'],max_len=128,prediction_batch_size=32)
PILOT_SEEDS=[7,999]
TARGET_GPU='RTX 4090'

def check_gpu_identity(name,capability,memory,count):
 if count!=1:raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES=0 before Python.')
 if not re.fullmatch(r'(?:NVIDIA\s+)?(?:GeForce\s+)?RTX 4090',name.strip(),re.I) or tuple(capability)!=(8,9):
  raise RuntimeError(f'Expected RTX 4090 desktop (Ada, compute capability 8.9); found {name}, {capability}. No training started.')
 if memory<22*1024**3:raise RuntimeError('Expected a full 24 GB-class RTX 4090; insufficient visible VRAM.')

def schedule(arm,seeds,paired=False):
 return [(a,s) for s in seeds for a in (['original','group'] if paired else [arm])]

ADAPTER_HASHES={7:'73e3fe26252bc36a8d74473d4051e0f8caa05446e41406cee44c80ff8d3213f4',88:'c274357d76b66b9310fed809b998b959c17916e8004194524de34fca498a4a20'}

def versions():
 out={}
 for n in ['torch','transformers','peft','bitsandbytes','accelerate','tokenizers','numpy','pandas','scikit-learn','safetensors']:
  try:out[n]=md.version(n)
  except md.PackageNotFoundError:out[n]=None
 return out

def verify_package():
 if sys.flags.optimize:raise RuntimeError("Do not run with Python -O; assertions are part of verification")
 for line in (ROOT/'MANIFEST.sha256').read_text().splitlines():
  digest,name=line.split('  ',1);p=ROOT/name
  if not p.is_file() or sha(p)!=digest:raise RuntimeError(f'Package checksum mismatch: {name}')
 report=json.loads((ROOT/'prepared/plan.json').read_text());p=ROOT/'prepared/plan.npz'
 ext=json.loads((ROOT/'prepared/extension.json').read_text())
 if sha(ROOT/'prepared/extension.npz')!=ext['sha256']:raise RuntimeError('Extension digest mismatch')
 if sha(p)!=report['plan_sha256']:raise RuntimeError('Plan digest mismatch')
 X,y,n,d=load_inputs();z=np.load(p,allow_pickle=False);validate_splits(z,z['component'],y,d)
 return report

def model_fingerprint(path):
 p=Path(path).resolve();required=['config.json','tokenizer.json','tokenizer_config.json'];files=[p/x for x in required];weights=sorted(p.glob('*.safetensors'))
 if not all(x.is_file() for x in files) or not weights:raise RuntimeError('Local model directory must include config, tokenizer and base safetensors (not just LoRA adapter)')
 cfg=json.loads((p/'config.json').read_text());
 if cfg.get('model_type')!='llama' or cfg.get('hidden_size')!=2048 or cfg.get('num_hidden_layers')!=16 or cfg.get('vocab_size')!=128256:raise RuntimeError('Not the expected LLaMA 3.2 1B architecture')
 files+=weights+sorted(p.glob('*.index.json'))+list(p.glob('special_tokens_map.json'))
 return {x.name:sha(x) for x in files}

def environment(torch):
 try:driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
 except Exception:driver='unavailable'
 p=torch.cuda.get_device_properties(0)
 return {'python':platform.python_version(),'versions':versions(),'cuda':torch.version.cuda,'driver':driver,'cudnn':torch.backends.cudnn.version(),'gpu':p.name,'gpu_bytes':p.total_memory,'gpu_uuid':str(getattr(p,'uuid','unavailable')),'capability':list(torch.cuda.get_device_capability(0)),'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_benchmark':torch.backends.cudnn.benchmark,'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_tf32':torch.backends.cudnn.allow_tf32}

def make_model(model_dir,seed,adapter=None,arm='original'):
 import torch
 from transformers import AutoModelForSequenceClassification,BitsAndBytesConfig
 from peft import LoraConfig,TaskType,get_peft_model,prepare_model_for_kbit_training,PeftModel
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 opts={'dtype':torch.float16} if arm=='fp16' else {'quantization_config':BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)}
 base=AutoModelForSequenceClassification.from_pretrained(str(model_dir),num_labels=2,**opts,device_map={'':0},ignore_mismatched_sizes=True,local_files_only=True,trust_remote_code=False)
 base.config.pad_token_id=128009
 if arm=='fp16':
  for param in base.parameters():param.requires_grad_(False)
  base.enable_input_require_grads();base.gradient_checkpointing_enable()
  base.config.use_cache=False
 else:base=prepare_model_for_kbit_training(base)
 if adapter:return PeftModel.from_pretrained(base,str(adapter),is_trainable=False,local_files_only=True)
 m=get_peft_model(base,LoraConfig(task_type=TaskType.SEQ_CLS,r=16,lora_alpha=32,target_modules=RECIPE['targets'],modules_to_save=['score'],lora_dropout=.05,bias='none'))
 if arm=='fp16':
  for p in m.parameters():
   if p.requires_grad:p.data=p.data.float()
  if not any(p.dtype==torch.float16 for p in base.parameters() if not p.requires_grad):raise RuntimeError('Expected FP16 frozen weights')
 names=[n for n,p in m.named_parameters() if p.requires_grad];count=sum(p.numel() for p in m.parameters() if p.requires_grad)
 if not any('score' in n for n in names) or not any('lora_' in n for n in names) or any('score' not in n and 'lora_' not in n for n in names) or not 3_300_000<=count<=3_550_000:raise RuntimeError(f'Unexpected trainable parameters: {count}; {names[:5]}')
 return m

def predict(model,ids,mask):
 import torch
 model.eval();out=[]
 with torch.inference_mode():
  for start in range(0,len(ids),32):
   x=torch.as_tensor(ids[start:start+32],dtype=torch.long,device='cuda:0');m=torch.as_tensor(mask[start:start+32],dtype=torch.long,device='cuda:0');l=model(input_ids=x,attention_mask=m).logits.detach().float().cpu().numpy()
   if l.shape!=(len(x),2) or not np.isfinite(l).all():raise RuntimeError('Nonfinite or malformed logits')
   out.append(l)
 return np.concatenate(out)

def evaluate(model,z,y,arm):
 split=ARMS[arm];key=representation_key(arm);suffix={'orig':'','alt':'_alt','long':'_long'}[key];tr=z[split+'_train'];te=z[split+'_test'];va=z[split+'_val'];ids=z[key+'_ids'];mask=z[key+'_mask'];g=group(ids,mask);seen=np.isin(g[te],g[tr]);clean=predict(model,ids[te],mask[te]);pc=clean.argmax(1);val=predict(model,ids[va],mask[va]);cache={hashlib.sha256(ids[te].tobytes()+mask[te].tobytes()).hexdigest():clean};arrays={'test_pool_index':te,'y':y[te],'group':g[te],'seen':seen,'clean_logits':clean,'clean_prediction':pc,'validation_pool_index':va,'validation_logits':val,'validation_y':y[va]};res={'validation_accuracy':float((val.argmax(1)==y[va]).mean()),'clean':metrics(y[te],pc,pc,g[te],seen),'attacks':{}}
 cluster_pool=z['original_test'][np.load(ROOT/'inputs/a26_flip_sets.npz',allow_pickle=False)['rf_seed11__vulnerable']];cluster=np.isin(te,cluster_pool)
 def cluster_stats(p,changed):
  out={}
  for label,ix in [('historical_cluster',cluster),('outside_cluster',~cluster)]:
   yy,cc,aa=y[te][ix],pc[ix],p[ix];mal=yy==1;eligible=mal&(cc==1);win=eligible&(aa==0)
   out[label]={'rows':int(ix.sum()),'malicious_rows':int(mal.sum()),'clean_detected':int(eligible.sum()),'clean_malicious_recall':ratio(int(eligible.sum()),int(mal.sum())),'clean_miss_rate':ratio(int((mal&(cc==0)).sum()),int(mal.sum())),'attacked_miss_rate':ratio(int((mal&(aa==0)).sum()),int(mal.sum())),'evaded':int(win.sum()),'row_asr':ratio(int(win.sum()),int(eligible.sum())),'changed_effective_inputs':int(changed[ix].sum()),'changed_clean_eligible':int((changed[ix]&eligible).sum())}
  return out
 res['clean'].update(cluster_stats(pc,np.zeros(len(te),bool)))
 keys=['historical_full','historical_window','group_full','group_window'] if arm!='device' else ['device_full','device_window']
 # Historical and new split-fitted surrogate tests are explicitly kept separate.
 for tag in keys:
  for ep in reference_eps(tag):
   k=f'{tag}_{ep:.2f}';ii=z[k+suffix+'_ids'];mm=z[k+suffix+'_mask'];digest=hashlib.sha256(ii.tobytes()+mm.tobytes()).hexdigest();l=cache.get(digest);
   if l is None:l=predict(model,ii,mm);cache[digest]=l
   p=l.argmax(1);m=metrics(y[te],pc,p,g[te],seen);m['unique_attacked_inputs']=len(np.unique(group(ii,mm)));changed=np.any(ii!=ids[te],axis=1)|np.any(mm!=mask[te],axis=1);m['changed_effective_inputs']=int(changed.sum());m.update(cluster_stats(p,changed));m['changed_clean_eligible']=int((changed&(y[te]==1)&(pc==1)).sum());res['attacks'][k]=m;arrays[k+'_logits']=l;arrays[k+'_prediction']=p
 return res,arrays

def completed(run,config):
 p=run/'DONE.json'
 if not p.exists():return False
 d=json.loads(p.read_text())
 if d['config']!=config:raise RuntimeError(f'Completed result config mismatch: {run}')
 for k,h in d['files'].items():
  if not (run/k).is_file() or sha(run/k)!=h:raise RuntimeError(f'Completed result integrity failure: {run/k}')
 return True

SMOKE_MAX_ATTEMPTS=16

# A step in Trainer's global_step can be an AMP-skipped optimizer attempt.
# Keep the research precision and GradScaler defaults; only the smoke scheduler
# and stopping rule differ. Never label skipped steps successful.
def make_step_guard(trainer,smoke):
 from transformers import TrainerCallback
 class StepGuard(TrainerCallback):
  def __init__(self):
   self.attempted=0;self.successful=0;self.skipped=0;self.streak=0;self.aborted=False;self.trace=[];self.scale_before=None
  def scale(self):
   scaler=getattr(trainer.accelerator,'scaler',None)
   return float(scaler.get_scale()) if scaler is not None else None
  def on_step_begin(self,args,state,control,**kwargs):
   self.scale_before=self.scale()
   return control
  def on_step_end(self,args,state,control,**kwargs):
   # Some Trainer/Accelerate versions report False even when GradScaler
   # skipped the optimizer update (observed on the actual RTX 4090 run).
   # A decrease in the scale is independent evidence of overflow/backoff.
   flag_skipped=bool(trainer.accelerator.optimizer_step_was_skipped)
   scale_after=self.scale()
   scale_backoff=(self.scale_before is not None and scale_after is not None and scale_after<self.scale_before)
   skipped=flag_skipped or scale_backoff
   self.attempted+=1
   if skipped:self.skipped+=1;self.streak+=1
   else:self.successful+=1;self.streak=0
   if smoke or skipped:
    event={'attempt':self.attempted,'global_step':state.global_step,'skipped':skipped,'accelerator_skip_flag':flag_skipped,'scale_backoff':scale_backoff,'scale_before':self.scale_before,'scale_after':scale_after}
    self.trace.append(event);print('AMP STEP:',event,flush=True)
   if self.streak>=SMOKE_MAX_ATTEMPTS:self.aborted=True;control.should_training_stop=True
   if smoke and self.successful:control.should_training_stop=True
   return control
  def report(self):
   return {'attempted':self.attempted,'successful':self.successful,'skipped':self.skipped,'aborted':self.aborted,'trace':self.trace,'final_scale':self.scale()}
 return StepGuard()

def run_one(a,z,y,seed,config,run):
 import torch
 from torch.utils.data import Dataset
 from transformers import Trainer,TrainingArguments
 from transformers.trainer_utils import get_last_checkpoint
 start=time.monotonic();run.mkdir(parents=True,exist_ok=True);cfg=run/'config.json'
 if cfg.exists() and json.loads(cfg.read_text())!=config:raise RuntimeError('Run config mismatch. Choose a different session.')
 atomic_json(cfg,config);split=ARMS[a.arm];key=representation_key(a.arm);tr=z[split+'_train'];ids=z[key+'_ids'];mask=z[key+'_mask']
 if a.smoke and a.arm=='context512':tr=tr[np.argsort(-mask[tr].sum(1),kind='stable')[:128]]
 class DS(Dataset):
  def __init__(self):self.ids=torch.tensor(ids[tr],dtype=torch.long);self.mask=torch.tensor(mask[tr],dtype=torch.long);self.y=torch.tensor(y[tr],dtype=torch.long)
  def __len__(self):return len(self.y)
  def __getitem__(self,i):return {'input_ids':self.ids[i],'attention_mask':self.mask[i],'labels':self.y[i]}
 trained=run/'TRAINED.json';saved_adapter=run/'trained_adapter';reuse=False
 if trained.exists():
  if not a.resume or a.smoke or a.adapter_dir:raise RuntimeError('Verified trained adapter already exists; use --resume to finish evaluation')
  td=json.loads(trained.read_text());
  if td['config']!=config or any(sha(run/k)!=v for k,v in td['files'].items()):raise RuntimeError('Saved training artifacts failed verification')
  reuse=True
 model=make_model(a.model_dir,seed,saved_adapter if reuse else a.adapter_dir,a.arm);trainer=None
 try:
  if a.adapter_dir is None and not reuse:
   args=TrainingArguments(output_dir=str(run/'checkpoints'),num_train_epochs=3,per_device_train_batch_size=8,gradient_accumulation_steps=4,learning_rate=2e-4,weight_decay=.01,fp16=True,eval_strategy='no',save_strategy='no' if a.smoke else 'epoch',save_total_limit=1,logging_steps=1 if a.smoke else 30,report_to='none',dataloader_num_workers=2,max_grad_norm=.3,warmup_steps=0 if a.smoke else 17,seed=seed,data_seed=seed,disable_tqdm=False,max_steps=SMOKE_MAX_ATTEMPTS if a.smoke else -1,**({"lr_scheduler_type":"constant"} if a.smoke else {}))
   trainer=Trainer(model=model,args=args,train_dataset=DS());guard=make_step_guard(trainer,a.smoke);trainer.add_callback(guard);ck=get_last_checkpoint(str(run/'checkpoints')) if (run/'checkpoints').is_dir() else None
   if ck and not a.resume:raise RuntimeError('Interrupted run found: use --resume with the same environment, or a new session')
   if not ck and (run/'trained_adapter').exists():raise RuntimeError('Incomplete run with adapter but no checkpoint. Use a new session; not silently retraining.')
   before={n:p.detach().float().cpu().clone() for n,p in model.named_parameters() if p.requires_grad} if a.smoke else None
   train_start=time.monotonic();trainer.train(resume_from_checkpoint=ck or None);train_seconds=time.monotonic()-train_start;atomic_json(run/'training_log.json',json.loads(json.dumps(trainer.state.log_history,default=lambda x:x.item() if hasattr(x,'item') else str(x),allow_nan=True),parse_constant=lambda x:None))
   atomic_json(run/'optimizer_audit.json',guard.report())
   if guard.aborted or guard.successful==0:raise RuntimeError('No verified AMP recovery / 16 consecutive skipped optimizer attempts. Inspect optimizer_audit.json. Do not launch further training.')
   if not all(torch.isfinite(p).all().item() for p in model.parameters() if p.requires_grad):raise RuntimeError('Nonfinite trainable parameters; refusing to save adapter.')
   if a.smoke:
    after={n:p.detach().float().cpu() for n,p in model.named_parameters() if p.requires_grad}
    if guard.successful!=1 or not 1<=guard.attempted<=SMOKE_MAX_ATTEMPTS or not all(torch.isfinite(v).all().item() for v in after.values()) or not any(not torch.equal(before[n],v) for n,v in after.items()):raise RuntimeError('Smoke failed: no verified finite parameter update. Do not launch paid pilot.')
    predict(model,ids[tr[:32]],mask[tr[:32]]);atomic_json(run/'smoke_result.json',{'status':'PASS','optimizer_steps':guard.successful,'attempted_steps':guard.attempted,'skipped_steps':guard.skipped,'verified_parameter_update':True,'training_seconds':train_seconds,'total_seconds':time.monotonic()-start,'peak_gpu_bytes':int(torch.cuda.max_memory_allocated(0)),'peak_reserved_bytes':int(torch.cuda.max_memory_reserved(0)),'research_result':False,'warmup_steps':0});atomic_json(run/'DONE.json',{'config':config,'files':{k:sha(run/k) for k in ['config.json','training_log.json','optimizer_audit.json','smoke_result.json']}});print('SMOKE PASS: one verified optimizer update plus inference; NOT a research result');return
   model.save_pretrained(str(run/'trained_adapter'),safe_serialization=True)
   atomic_json(trained,{'config':config,'training_seconds':train_seconds,'files':{k:sha(run/k) for k in ['training_log.json','optimizer_audit.json','trained_adapter/adapter_config.json','trained_adapter/adapter_model.safetensors']}})
  else:train_seconds=td['training_seconds'] if reuse else 0.
  result,arrays=evaluate(model,z,y,a.arm);result.update({'effective_arm_recipe':arm_recipe(a.arm),'arm':a.arm,'seed':seed,'training_seconds':train_seconds,'total_seconds':time.monotonic()-start,'peak_gpu_bytes':int(torch.cuda.max_memory_allocated(0)),'adapter_evaluation_only':a.adapter_dir is not None,'reference_note':'Historical stress uses the original RF fit, not a group-disjoint surrogate. Group/device RF strength is reported separately in plan.json.'});save_npz(run/'predictions.npz',**arrays);atomic_json(run/'metrics.json',result)
  keep=['config.json','predictions.npz','metrics.json']
  if a.adapter_dir is None:keep+=['training_log.json','optimizer_audit.json','trained_adapter/adapter_config.json','trained_adapter/adapter_model.safetensors']
  atomic_json(run/'DONE.json',{'config':config,'files':{k:sha(run/k) for k in keep}});print('COMPLETE',a.arm,seed,'seconds',round(result['total_seconds'],1),flush=True)
 finally:
  del model,trainer;gc.collect();torch.cuda.empty_cache()

def session_config(env,base,report):
 return {'environment':env,'base_sha256':base,'plan_sha256':report['plan_sha256'],'recipe':RECIPE,'arm_recipes':{k:arm_recipe(k) for k in ARMS},'extension_sha256':sha(ROOT/'prepared/extension.npz'),'package_sha256':sha(ROOT/'MANIFEST.sha256')}

def require_smoke(session,shared,arm='original'):
 run=session/'smoke'/arm/'seed_7'
 cfg=dict(shared,mode='smoke',seed=7,arm=arm,adapter_sha256=None)
 if not completed(run,cfg):raise RuntimeError('Run the verified --smoke in this exact session before training.')
 r=json.loads((run/'smoke_result.json').read_text())
 if r.get('status')!='PASS' or r.get('optimizer_steps')!=1 or not 1<=r.get('attempted_steps',0)<=SMOKE_MAX_ATTEMPTS or r.get('skipped_steps')!=r['attempted_steps']-1 or r.get('verified_parameter_update') is not True or r.get('research_result') is not False:raise RuntimeError('Smoke evidence failed validation.')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',type=Path);p.add_argument('--check',action='store_true');p.add_argument('--arm',choices=ARMS,default='original');p.add_argument('--seeds',default=None);p.add_argument('--max-runs',type=int,default=1);p.add_argument('--out',type=Path);p.add_argument('--session');p.add_argument('--confirm-paid',action='store_true');p.add_argument('--allow-version-drift',action='store_true');p.add_argument('--ack-weak-surrogate',action='store_true');p.add_argument('--allow-device-clean-study',action='store_true');p.add_argument('--adapter-dir',type=Path);p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--pilot',action='store_true',help='Exactly original/group for seeds 7 and 999, subject to max-runs');p.add_argument('--paired',action='store_true',help='Original/group on matching seeds; explicit extension after pilot');a=p.parse_args()
 report=verify_package();print('CPU package checks passed. Group/device surrogate results:',{k:v['0.01']['asr'] for k,v in report['rf'].items()},flush=True)
 if a.model_dir is None:
  if a.check:return
  p.error('--model-dir required')
 if a.pilot and a.paired:p.error('Choose --pilot or --paired, not both')
 if (a.pilot or a.paired) and (a.smoke or a.adapter_dir or a.arm!='original'):p.error('Paired training cannot be combined with smoke, saved adapters or another arm')
 if a.pilot and a.seeds is not None:p.error('Pilot seeds are fixed at 7 and 999')
 if a.pilot and not 1<=a.max_runs<=4:p.error('Pilot permits at most four new trainings')
 if a.smoke and (a.arm not in ['original','context512','fp16'] or a.seeds not in (None,'7') or a.adapter_dir or a.max_runs!=1):p.error('Smoke requires original, context512 or fp16, seed 7, one step')
 if not a.check and (not a.confirm_paid or not a.session or not a.out):p.error('GPU execution requires --confirm-paid --session --out')
 if a.max_runs<1:p.error('--max-runs must be positive')
 if not a.check and (a.pilot or a.paired or a.arm in ['group','alternative','matched','device']) and not a.ack_weak_surrogate:p.error('CPU reference is weak; review plan.json and acknowledge --ack-weak-surrogate for qualified follow-up')
 if not a.check and a.arm=='device' and not a.allow_device_clean_study:p.error('Device surrogate has zero evasion; explicit clean-study approval required')
 seeds=PILOT_SEEDS if a.pilot else SEEDS if a.seeds=='all' else STABLE if a.seeds=='stable' else [int(i) for i in (a.seeds or '7').split(',')]
 if len(seeds)!=len(set(seeds)) or any(s not in SEEDS for s in seeds):p.error('Use distinct original seeds only')
 if a.paired and a.seeds is None:p.error('Paired extension requires explicit --seeds')
 if a.adapter_dir:
  if a.arm!='original' or len(seeds)!=1 or seeds[0] not in ADAPTER_HASHES:p.error('Historical adapter eval requires original arm and seed 7 or 88')
  if sha(a.adapter_dir/'adapter_model.safetensors')!=ADAPTER_HASHES[seeds[0]]:raise RuntimeError('Historical adapter fingerprint mismatch')
 vs=versions();missing=[k for k,v in vs.items() if v is None]
 if missing:raise RuntimeError(f'Missing packages: {missing}. Install in a CPU environment first.')
 drift={k:(v,vs[k]) for k,v in HIST.items() if vs[k].split('+')[0]!=v}
 if drift and not a.allow_version_drift:raise RuntimeError(f'Historical runtime differs: {drift}; review explicitly, never assume equivalence')
 if drift:print('EXPLICIT HISTORICAL VERSION DRIFT:',drift,flush=True)
 print('Verifying local base model fingerprint and exact tokenizer outputs before allocating GPU memory',flush=True);base=model_fingerprint(a.model_dir);verify_hf(a.model_dir,ROOT/'prepared/plan.npz');verify_extension_hf(a.model_dir)
 if a.check:print('PASS: CPU and local model checks; no GPU training started');return
 import torch
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. No training started.')
 if torch.cuda.device_count()!=1:raise RuntimeError('Expose exactly one GPU before Python.')
 gpu=torch.cuda.get_device_properties(0);check_gpu_identity(gpu.name,torch.cuda.get_device_capability(0),gpu.total_memory,torch.cuda.device_count())
 if torch.version.cuda!='12.8' and not a.allow_version_drift:raise RuntimeError(f'Original CUDA runtime was 12.8; found {torch.version.cuda}. Explicitly review version drift.')
 env=environment(torch);shared=session_config(env,base,report);session=a.out/a.session;session.mkdir(parents=True,exist_ok=True);lock=session/'RUNNING.lock'
 try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 except FileExistsError:raise RuntimeError(f'Another run may be active: {lock}. Only remove after confirming no process is running.')
 try:
  meta=session/'runtime_4090.json'
  if meta.exists() and json.loads(meta.read_text())!=shared:raise RuntimeError('Session GPU/environment/model/plan/package changed. Use a new session and repeat smoke and paired controls.')
  if not meta.exists():atomic_json(meta,shared)
  if not a.smoke:
   require_smoke(session,shared)
   if a.arm in ['context512','fp16']:require_smoke(session,shared,a.arm)
  if a.paired or (not a.smoke and a.arm in ['matched','context512','fp16','alternative','device']):
   for arm,seed in schedule('original',PILOT_SEEDS,True):
    cfg=dict(shared,mode='training',arm=arm,seed=seed,adapter_sha256=None)
    if not completed(session/'training'/arm/f'seed_{seed}',cfg):raise RuntimeError('Complete the four-run pilot before a paired extension.')
  mode='smoke' if a.smoke else 'historical_adapter' if a.adapter_dir else 'training'
  folder='smoke' if a.smoke else 'adapter_eval' if a.adapter_dir else 'training'
  z=load_plan();X,y,_,_=load_inputs();n=0
  jobs=schedule(a.arm,seeds,a.pilot or a.paired);print('Ordered run schedule:',jobs,'new-run cap:',a.max_runs,flush=True)
  for arm,seed in jobs:
   a.arm=arm;config=dict(shared,mode=mode,seed=seed,arm=arm,adapter_sha256=ADAPTER_HASHES[seed] if a.adapter_dir else None);run=session/folder/arm/f'seed_{seed}'
   if completed(run,config):print('Skip verified completed run',arm,seed,flush=True);continue
   if n>=a.max_runs:break
   if not a.smoke and not a.adapter_dir and arm in ['context512','fp16','matched']:
    required=['original','group'] if arm=='matched' else ['original']
    for ref in required:
     cfg=dict(shared,mode='training',arm=ref,seed=seed,adapter_sha256=None)
     if not completed(session/'training'/ref/f'seed_{seed}',cfg):raise RuntimeError(f'Complete matching {ref} seed {seed} before {arm}')
   if a.smoke and run.exists() and (run/'trained_adapter').exists():raise RuntimeError('Interrupted legacy smoke; use a fresh session')
   torch.cuda.reset_peak_memory_stats(0);run_one(a,z,y,seed,config,run);n+=1
  print('New runs completed:',n,'(smoke not a research result)')
 finally:lock.unlink(missing_ok=True)
if __name__=='__main__':main()
