#!/usr/bin/env bash
set -euo pipefail
cd "${1:-/workspace}"

required=(
  results/final/config.yaml
  results/final/metrics.json
  results/final/history.csv
  results/final/test_predictions.csv
  results/final/test_classification_report.csv
  results/final/test_confusion_matrix.png
  results/final/evaluation_manifest.json
  models/final/mobilenetv2_t06.keras
  data/splits/test.csv
  docs/DATASET_CARD.md
)
for f in "${required[@]}"; do
  [[ -s "$f" ]] || { echo "Missing or empty: $f" >&2; exit 1; }
done

python - <<'PY'
import json
from pathlib import Path
m=json.loads(Path('results/final/evaluation_manifest.json').read_text())
assert m['state']=='completed'
assert m['test_evaluations']==1
assert m['selected_treatment']=='T06'
assert m['final_seed']==12107
print('Final evaluation manifest: OK')
PY

snapshot="backups/final_delivery"
mkdir -p "$snapshot/results/final" "$snapshot/models/final" "$snapshot/docs" "$snapshot/data/doe" "$snapshot/data/splits" "$snapshot/configs" "$snapshot/src"
cp -a results/final/. "$snapshot/results/final/"
cp -a models/final/mobilenetv2_t06.keras "$snapshot/models/final/"
cp -a docs/DATASET_CARD.md "$snapshot/docs/"
cp -a data/doe/. "$snapshot/data/doe/"
cp -a data/splits/. "$snapshot/data/splits/"
cp -a configs/final_model.yaml configs/baseline.yaml "$snapshot/configs/"
cp -a src/final_evaluation.py src/dataset.py src/model.py src/metrics.py src/reproducibility.py "$snapshot/src/"

python - <<'PY'
from pathlib import Path
import hashlib,json
root=Path('.')
files=[
 'results/final/config.yaml','results/final/metrics.json','results/final/history.csv',
 'results/final/test_predictions.csv','results/final/test_classification_report.csv',
 'results/final/test_confusion_matrix.png','results/final/evaluation_manifest.json',
 'models/final/mobilenetv2_t06.keras','data/splits/test.csv','docs/DATASET_CARD.md'
]
h={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}
out=root/'results/final/FINAL_ARTIFACTS_SHA256.json'
out.write_text(json.dumps(h,indent=2)+'\n')
copy=root/'backups/final_delivery/results/final/FINAL_ARTIFACTS_SHA256.json'
copy.write_text(out.read_text())
print(out.read_text())
PY

chmod a-w results/final/* models/final/mobilenetv2_t06.keras data/splits/test.csv docs/DATASET_CARD.md || true

echo "Final artifacts frozen under results/final and backed up to $snapshot"
echo "Run: git add docs/DATASET_CARD.md results/final/FINAL_ARTIFACTS_SHA256.json configs/final_model.yaml src/final_evaluation.py"
echo "Do not add models/final/mobilenetv2_t06.keras unless Git LFS is configured."
