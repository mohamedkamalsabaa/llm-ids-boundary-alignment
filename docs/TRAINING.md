# Training and inference\n\n## Reproduce follow-up experiments (GPU)

The results archive can be verified without GPU. To repeat training, create an execution copy, not an edit of the archived package:

```sh
python prepare_replay.py --dest ../ids_replay
```

This creates a new execution manifest excluding only the omitted historical adapter binaries. Its package fingerprint differs from the recorded V3 execution, while the training/evaluation source and numeric plans remain identical. To reproduce the complete original package fingerprint and enable the historical7/historical88 stages, provide an authorized local directory containing `seed_7/adapter_model.safetensors` and `seed_88/adapter_model.safetensors`:

```sh
python prepare_replay.py --dest ../ids_replay_exact --historical-adapters /path/to/historical_adapters
```

The script checks both files against the actual execution manifest. Neither historical nor new adapter binaries, base model weights, checkpoints, or virtual environments are redistributed. Use the original authorized Kaggle model `metaresearch/llama-3.2/transformers/1b-instruct/1`; compare its files with `results/followup/runtime_4090.json` before running. See [ENVIRONMENT.md](../ENVIRONMENT.md) and install PyTorch 2.8.0+cu128 from the official CUDA 12.8 wheel index, followed by the pinned `followup_experiments/requirements-4090.txt` in an isolated environment. Run the commands below from the execution copy (not the archival directory). Use a **new** output/session, not the archived results.

```sh
python stage.py --stage check_model --model /path/to/model
python stage.py --stage original_smoke --model /path/to/model --out ../new_results --session replay --confirm-paid
python stage.py --stage pilot --model /path/to/model --out ../new_results --session replay --max-runs 4 --confirm-paid
python stage.py --stage paired --model /path/to/model --out ../new_results --session replay --max-runs 16 --confirm-paid
python stage.py --stage matched --model /path/to/model --out ../new_results --session replay --max-runs 6 --confirm-paid
python stage.py --stage context_smoke --model /path/to/model --out ../new_results --session replay --confirm-paid
python stage.py --stage context --model /path/to/model --out ../new_results --session replay --max-runs 10 --confirm-paid
python stage.py --stage fp16_smoke --model /path/to/model --out ../new_results --session replay --confirm-paid
python stage.py --stage fp16 --model /path/to/model --out ../new_results --session replay --max-runs 6 --confirm-paid
python stage.py --stage summary --out ../new_results --session replay
```

Stop if any smoke or full run fails. Stage caps, completion markers and environment checks remain unchanged. Run the two `historical7` and `historical88` stages only in the execution copy with the original historical weights. The `alternative` and `device` stages were optional plans and are **not** completed experiments in the manuscript. The included `PROTOCOL.md`, `README_AR.md`, `VALIDATION.json` and `Run_Final_RTX4090.ipynb` are frozen pre-execution records, not current status reports. Use the command-line instructions above for the current release.


