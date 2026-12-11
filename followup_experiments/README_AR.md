# التجارب النهائية المقترحة للورقة — RTX 4090

هذه حزمة خاصة منفصلة عن مستودع الورقة. لا تحتوي على أكواد رسم. تتضمن البيانات المعالجة الأصلية، خطة التقسيم المجمدة، امتداد 512 token وميزانية 0.02، وأوزان Adapter 7 و88 التاريخية المستعادة من ملفات المستخدم. لا تتضمن أوزان LLaMA الأساسية ولا تقوم بالتنزيل أو التدريب تلقائيًا. راجع تراخيص النموذج والبيانات قبل إعادة توزيع الحزمة علنًا.

## 1. قبل دفع تكلفة الكارت

فك الحزمة في مجلد جديد. **استخدم هذه النسخة بدل الحزمة السابقة**. لا تخلط نتائجها مع مجلد session القديم؛ اسم الجلسة الجديد `rtx4090_final`.

```bash
cd /workspace
unzip ids-reviewer-final-rtx4090.zip -d ids4090_final
cd ids4090_final/ids_followup_experiments
python -m pip install -r requirements-cpu.txt
python selftest.py
python test_4090.py
python test_extension.py
python test_notebook.py
python test_summary.py
python run.py --check
```

نفذ فحوص CPU على جهازك المحلي أولًا إن أمكن. `VALIDATION.json` يوضح الاختبارات الفعلية والاختبارات بالمحاكاة. `prepared/reviewer_cpu_audit.json` أدلة CPU الفعلية. `prepared/extension.json` نتائج امتداد الخطة. الفحص الحقيقي على CUDA غير ممكن في بيئة إعداد الحزمة. لا تعتبر الاختبارات الوهمية نتائج LLM.

## 2. تجهيز السيرفر والنموذج

استأجر RTX 4090 مكتبية واحدة 24GB، Linux/JupyterLab، مساحة دائمة للنتائج والأوزان. اجعل CUDA_VISIBLE_DEVICES=0. اختر نفس إصدار LLaMA-3.2-1B-Instruct الذي استعملته من قبل، وحمّله إلى مجلد محلي يحتوي على config.json وtokenizer.json وtokenizer_config.json وbase safetensors. إذا لم تكن لديك الأوزان، اطلب الوصول على https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct ثم نزّلها باستخدام عميل Hugging Face المرخص بحسابك. لا تضع access token في الكود أو النتائج. مثال لمسارات العمل:

```bash
export MODEL=/workspace/models/llama-3.2-1b-instruct
export OUT=/workspace/ids4090_results
export CUDA_VISIBLE_DEVICES=0
nvidia-smi
python --version
python -m pip show torch transformers peft bitsandbytes accelerate tokenizers
python stage.py --stage check_model --model "$MODEL"
```

راجع `HISTORICAL_ENVIRONMENT.txt`. الإصدارات التاريخية ليست lockfile مضمونة التثبيت. إذا اختلفت البيئة، لا تغير الحزم عشوائيًا: افحصها أولًا. عند قبول الاختلاف صراحة استخدم `--allow-version-drift` في كل أمر يتعامل مع النموذج. هذا لا يسمح بتغيير البيئة داخل الجلسة ولا يثبت تطابقها مع 5090. فحص HF الحقيقي يتحقق من تطابق التمثيلات القديمة والجديدة كلها مع المصفوفات المجمدة، قبل GPU. إذا فشل توقف.

## 3. شغّل خطوة واحدة فقط في البداية

الأوامر التالية تستخدم المسارات المحددة أعلاه. لا تنفذ كل المراحل مرة واحدة. اضبط `--max-runs` لعدد الوظائف الجديدة في الاستدعاء. كل تشغيل مكتمل يتم التحقق من بصماته وتجاوزه في الاستكمال.

```bash
python stage.py --stage original_smoke --model "$MODEL" --out "$OUT" --confirm-paid
```

المطلوب ظهور `SMOKE PASS`. اختبار واحد على Original/seed7، warmup=0 فقط لهذا الاختبار لكي تكون أول خطوة غير صفرية. إعداد التدريب البحثي يبقى warmup=17. إذا فشل ابعت الخطأ؛ لا تبدأ Pilot. لا تُعد تشغيل نفس الأمر بلا داعٍ؛ نجاحه محفوظ.

## 4. تقييم الـAdapters التاريخية (بدون تدريب جديد)

```bash
python stage.py --stage historical7 --model "$MODEL" --out "$OUT" --confirm-paid
python stage.py --stage historical88 --model "$MODEL" --out "$OUT" --confirm-paid
python stage.py --stage summary --out "$OUT"
```

الأوزان الأصلية مرفقة تحت `historical_adapters`. لا تحذفها. يقارن البرنامج بصماتها. هذه إعادة inference على 4090 عند 0.01 و0.02 و0.05 و0.10 للمرجعين التاريخيين، وتقييم المدخلات المختلفة. لا تخلط هذه النتائج مع تدريبات 4090 الجديدة. قد تختلف نتائج inference عن البيئة التاريخية.

## 5. Pilot: أول زوج ثم الزوج الثاني

```bash
python stage.py --stage pilot --model "$MODEL" --out "$OUT" --max-runs 2 --confirm-paid
python stage.py --stage summary --out "$OUT"
```

الزوج الأول Original/7 ثم Group/7. راجع Clean Recall ومعدلات الفشل في المجموعة الـ300 وخارجها قبل استكمال الزوج الثاني. بعد قبول النتيجة أعد نفس أمر pilot بحد 2 لتشغيل Original/999 ثم Group/999. تشغيل pilot مرة ثالثة لا يعيد الأربع إذا كانت مكتملة. لا تعتبر زوجين إثباتًا نهائيًا أو تختار seeds إضافية وفق النتيجة.

## 6. التوسيع بعد نجاح Pilot وتحليل النتائج

| Stage | العدد المخطط الجديد | الهدف |
|---|---:|---|
| paired | 16 بعد الأربعة | إكمال عشرة seeds لكل من Original وGroup |
| matched | 6 | ضابط نفس حجم التدريب وتوزيع الفئات |
| context_smoke | خطوة واحدة فقط | اختبار VRAM وسلامة 512 tokens |
| context | 10 | مقارنة 512 مع 128 على التقسيم الأصلي نفسه |
| fp16_smoke | خطوة واحدة فقط | اختبار LoRA على base FP16 |
| fp16 | 6 مشروطة | مقارنة NF4 مع FP16 LoRA |
| alternative | 10 اختيارية | ترتيب الخصائص على تقسيم group |
| device | 10 اختيارية | التعميم على جهاز محدد غير مدرب عليه |

الـ36 الأساسية تشمل الأربع بالفعل. FP16 يرفع الإجمالي إلى 42 إن كان مفيدًا. لا نوصي تلقائيًا بالـalternative أو device أو إعادة تدريبات CICIoT2023، لأن ذلك قد يضيف تكلفة دون دليل حاسم. لا يدرب الكود CICIoT2023: مصفوفاتها التاريخية الأصلية غير متاحة، والهجوم التاريخي ضعيف (0.316%). عدم وجودها لا يسمح باستنتاج تعميم الظاهرة. انظر PROTOCOL.md.

نفذ مرحلة واحدة فقط لكل أمر، مثال بعد اعتماد استكمال paired:

```bash
python stage.py --stage paired --model "$MODEL" --out "$OUT" --max-runs 2 --confirm-paid
```

كرر الأمر حتى يكمل 20 إجمالًا، ثم `matched` (6) بنفس الصيغة. بعد ذلك `context_smoke` ثم `context` بحد 2. إذا قررنا إجراء ablation على الدقة نفذ `fp16_smoke` ثم `fp16` بحد 2. لا يمكن تشغيل context أو fp16 دون smoke الخاص بهما ونظير original لنفس seed. الأوامر لن تبدأ أي مرحلة لاحقة تلقائيًا. يمكن تنفيذ `--dry-run` مع أي stage قبل البدء. الـalternative يستخدم أول 40 feature بترتيب مختلف، ولا يكسر تصادم الـ300 نفسه. اختبار 512 أثبت بالفعل على CPU أن أول 40 خصائص ما زالت مدخلًا واحدًا للـ300، وإن زاد عدد التمثيلات المختلفة عمومًا. قياس 512 يستخدم نفس numeric stress arrays بعد إعادة ترميزها، وليس هجومًا محسّنًا للسياق الجديد.

## 7. بديل Notebook

افتح `Run_Final_RTX4090.ipynb` من المجلد المفكوك. الخلايا الست: المسارات، CPU checks، فحص النموذج، اختيار المرحلة، تنفيذ المرحلة، التلخيص. كل الخلايا آمنة افتراضيًا ولا تدرب. عدل `CHECK_MODEL=True` بعد تجهيز النموذج. ثم غيّر `ACTION` إلى المرحلة المطلوبة و`CONFIRM_PAID=True`، وشغّل خلية الاختيار ثم خلية التنفيذ. خلية التلخيص تعمل فقط عند وجود نتيجة. لا تنفذ Run All بعد تفعيل مرحلة مدفوعة إلا إذا كنت تقصد تشغيلها. CLI وNotebook يستخدمان نفس runner.

## 8. حفظ النتائج واستكمالها

```bash
python stage.py --stage summary --out "$OUT"
```

أرسل مجلد `$OUT/rtx4090_final` أو على الأقل `metrics_all.csv`, `summary_by_arm.csv`, `paired_comparisons.csv`, `coverage.json`, `runtime_4090.json`, `training`, `adapter_eval`, `smoke`. احتفظ بالأوزان والـcheckpoint على مساحة دائمة. بعد انقطاع التشغيل، أعد نفس الأمر فقط على نفس البيئة. لا تحذف RUNNING.lock إلا بعد التأكد من توقف العملية. إذا تغيّر GPU/UUID/Driver/بيئة التشغيل، ابدأ جلسة منفصلة ولا تدمجها كأنها متطابقة. الاستكمال من آخر epoch وقد يفقد جزءًا من epoch الجاري. تحقق من `DONE.json`؛ أي فشل لا يسجل نتيجة بحثية مكتملة.

## 9. تفسير النتائج

لا تعتبر ASR=0 متانة مطلقة. المجموعة الجديدة قد تكون clean missed أو لا يتغير مدخلها فعليًا. احسب clean malicious recall، attacked miss rate، row ASR وgroup ASR، seen/unseen، cluster/outside، وعدد المدخلات المتغيرة فعليًا. ضع نتائج historical stress منفصلة عن group-fitted references. `metrics_all.csv` يفصل `mode=historical_adapter` عن `mode=training`. `paired_comparisons.csv` يقارن فقط نفس test rows ونفس seeds. `PROTOCOL.md` يوضح حدود التعميم ومشكلة CICIoT2023 والـFP16. لا يوجد وعد بمطابقة 5090 أو زمن تشغيل معين. استخدم الوقت الحقيقي والذاكرة من smoke وpilot لتقدير التكلفة، ولا تدفع لتجارب غير حاسمة.
