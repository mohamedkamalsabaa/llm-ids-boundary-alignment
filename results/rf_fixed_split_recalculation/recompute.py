"""Fresh CPU RF checks on the archived split, not a five-sampling-seed replay."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

p = argparse.ArgumentParser()
p.add_argument('--split', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
z = np.load(a.split, allow_pickle=False)
for part, count in [('train', 6000), ('val', 2000), ('test', 2000)]:
    assert z['X_' + part].shape == (count, 115)
    assert np.isfinite(z['X_' + part]).all()
    assert set(np.unique(z['y_' + part])) == {0, 1}
rows = []
predictions = {'test_row': np.arange(2000), 'y_true': z['y_test']}
for name, n in [('full_115', 115), ('shared_prefix_7', 7), ('llama_prefix_10', 10)]:
    start = time.perf_counter()
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)
    model.fit(z['X_train'][:, :n], z['y_train'])
    pred = model.predict(z['X_test'][:, :n])
    y = z['y_test']
    row = dict(configuration=name, feature_count=n, features=z['feature_names'][:n].tolist(),
               n_estimators=100, random_state=42, n_jobs=1,
               accuracy=float(accuracy_score(y, pred)), precision=float(precision_score(y, pred)),
               recall=float(recall_score(y, pred)), f1=float(f1_score(y, pred)),
               errors=int((y != pred).sum()), error_test_rows=np.flatnonzero(y != pred).tolist(),
               confusion_matrix_true_rows_predicted_columns=confusion_matrix(y, pred, labels=[0,1]).tolist(),
               elapsed_seconds=time.perf_counter()-start)
    rows.append(row)
    predictions[name] = pred
    print(name, row['accuracy'], 'errors', row['errors'], 'seconds', round(row['elapsed_seconds'], 2), flush=True)
report = dict(new_cpu_recalculation=True, historical_results_modified=False,
              five_sampling_seed_experiment_completed=False,
              limitation='Only the archived seed-42 split is available. The five sampling-seed experiment requires the full source corpus and varies sampling, splitting and RF seed together.',
              split_sha256=hashlib.sha256(a.split.read_bytes()).hexdigest(),
              python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
              train_size=6000, validation_size=2000, test_size=2000,
              validation_used_for_fitting=False, no_additional_scaling=True, results=rows)
(a.out/'results.json').write_text(json.dumps(report, indent=2)+'\n')
with (a.out/'test_predictions.csv').open('w', newline='') as f:
    w=csv.writer(f);w.writerow(predictions);w.writerows(zip(*predictions.values()))
