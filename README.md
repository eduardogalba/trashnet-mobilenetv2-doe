# Final delivery preparation

Copy `docs/` and `scripts/` to the project root.

Run the freeze script inside the notebook container after checking that all final artifacts are present:

```bash
python -c "import json; m=json.load(open('/workspace/results/final/evaluation_manifest.json')); assert m['state']=='completed' and m['test_evaluations']==1; print('OK')"
bash /workspace/scripts/freeze_final_artifacts.sh /workspace
```

The script validates required files, creates `results/final/FINAL_ARTIFACTS_SHA256.json`, creates `backups/final_delivery/`, and marks the canonical final artifacts read-only.

If root ownership prevents future maintenance on the WSL host, use:

```bash
sudo chown -R "$USER":"$USER" docs scripts results/final backups/final_delivery
```

Recommended Git operations:

```bash
git add docs/DATASET_CARD.md scripts/freeze_final_artifacts.sh \
  results/final/FINAL_ARTIFACTS_SHA256.json configs/final_model.yaml src/final_evaluation.py
git commit -m "Freeze final evaluation and add Dataset Card"
git rev-parse HEAD > backups/final_delivery/git_commit.txt
```

Do not commit the model unless Git LFS is configured. Keep `backups/` ignored.
