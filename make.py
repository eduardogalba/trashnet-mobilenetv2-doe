import json,zipfile,ast
from pathlib import Path
r=Path('/mnt/data/_build12'); (r/'src').mkdir(exist_ok=True); (r/'configs').mkdir(exist_ok=True); (r/'notebooks').mkdir(exist_ok=True)
(r/'configs/final_model.yaml').write_text('''base_config: /workspace/configs/baseline.yaml
recommendation_file: /workspace/results/doe_analysis/recommended_treatment.json
confirmation_summary: /workspace/results/confirmation/confirmation_summary.json
confirmation_registry: /workspace/data/doe/confirmation_results.csv
confirmation_fingerprint: /workspace/data/doe/confirmation_results_SHA256.json
final_seed: 12107
expected_treatment: T06
expected_learning_rate: 0.001
expected_dropout: 0.2
expected_augmentation: strong
output_dir: /workspace/results/final
model_dir: /workspace/models/final
''')
source='''"""One-time final training and held-out test evaluation for frozen T06."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from sklearn.metrics import classification_report, confusion_matrix
from src.config import load_config
from src.dataset import load_split, make_dataset
from src.model import build_model, build_callbacks
from src.metrics import evaluate_predictions, save_confusion_matrix
from src.reproducibility import configure_reproducibility, configure_gpu_memory_growth

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
DOE_SEEDS = {1103,2207,3301,4409,5501}
CONFIRMATION_SEEDS = {6607,7703,8807,9901,10103}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check_fingerprint(file_path, fingerprint_path):
    manifest = json.loads(Path(fingerprint_path).read_text())
    expected = manifest.get("sha256") or manifest.get(Path(file_path).name)
    if not expected or sha(file_path) != expected:
        raise RuntimeError(f"Fingerprint mismatch for {file_path}")

def prepare(spec_path):
    spec = yaml.safe_load(Path(spec_path).read_text())
    base = load_config(spec["base_config"])
    rec = json.loads(Path(spec["recommendation_file"]).read_text())
    summary = json.loads(Path(spec["confirmation_summary"]).read_text())
    check_fingerprint(spec["confirmation_registry"],spec["confirmation_fingerprint"])
    confirmations = pd.read_csv(spec["confirmation_registry"])
    assert len(confirmations)==5 and (confirmations.status=="completed").all()
    assert set(confirmations.seed)==CONFIRMATION_SEEDS
    assert rec["selected_treatment"]==spec["expected_treatment"]=="T06"
    assert float(rec["learning_rate"])==float(spec["expected_learning_rate"])==0.001
    assert float(rec["dropout"])==float(spec["expected_dropout"])==0.2
    assert rec["augmentation_level"]==spec["expected_augmentation"]=="strong"
    assert summary["ready_for_final_test"] is True
    assert int(spec["final_seed"]) not in DOE_SEEDS|CONFIRMATION_SEEDS
    assert base["model"]["trainable_backbone"] is False
    assert base["training"]["batch_size"]==16
    assert base["training"]["max_epochs"]==30
    base["experiment"].update(name="final",run_id="mobilenetv2_t06",seed=int(spec["final_seed"]))
    base["training"]["learning_rate"]=0.001
    base["model"]["dropout"]=0.2
    base["augmentation"]["level"]="strong"
    return spec,base

def dataset(frame,config,training):
    return make_dataset(frame,project_root=config["paths"]["project_root"],class_names=CLASSES,
        image_size=(224,224),batch_size=16,training=training,
        seed=config["experiment"]["seed"],
        augmentation_level="strong" if training else "none",cache=False)

def run(spec_path):
    spec,config=prepare(spec_path)
    output=Path(spec["output_dir"]); model_dir=Path(spec["model_dir"])
    model_path=model_dir/'mobilenetv2_t06.keras'
    # Refuse reruns, including partially interrupted attempts, to protect the one-time test.
    if output.exists() or model_path.exists():
        raise FileExistsError("Final run artifacts already exist. Inspect them; do not rerun the held-out test.")
    configure_reproducibility(config["experiment"]["seed"],config["runtime"].get("deterministic_ops",True))
    gpu=configure_gpu_memory_growth()
    if not gpu: raise RuntimeError("GPU unavailable")
    root=Path(config["paths"]["project_root"])
    train=load_split(root/config["paths"]["train_csv"],CLASSES)
    val=load_split(root/config["paths"]["validation_csv"],CLASSES)
    assert len(train)==1766 and len(val)==379
    output.mkdir(parents=True); model_dir.mkdir(parents=True,exist_ok=True)
    (output/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    (output/'evaluation_manifest.json').write_text(json.dumps({"state":"training","test_evaluations":0,
       "final_seed":config["experiment"]["seed"],"selected_treatment":"T06"},indent=2))
    train_ds=dataset(train,config,True); val_ds=dataset(val,config,False)
    model=build_model(config,len(CLASSES))
    start=time.perf_counter()
    history=model.fit(train_ds,validation_data=val_ds,epochs=30,
        callbacks=build_callbacks(config,str(model_path)),verbose=config["runtime"].get("verbose",1))
    elapsed=time.perf_counter()-start
    hist=pd.DataFrame(history.history); hist.index.name="epoch_index"
    hist.to_csv(output/'history.csv')
    val_loss,val_accuracy=model.evaluate(val_ds,verbose=0)
    val_metrics,_,_,_=evaluate_predictions(model,val_ds,CLASSES)
    # The checkpoint is selected by validation loss, never by the held-out test.
    if not model_path.exists(): raise RuntimeError("Missing best checkpoint")
    best_model=tf.keras.models.load_model(model_path)
    # First and only test-set access occurs after training and checkpoint selection.
    test=load_split(root/config["paths"]["test_csv"],CLASSES)
    assert len(test)==379
    test_ds=dataset(test,config,False)
    test_loss,test_accuracy=best_model.evaluate(test_ds,verbose=0)
    scores,report,predictions,matrix=evaluate_predictions(best_model,test_ds,CLASSES)
    predictions.insert(0,"filepath",test["filepath"].to_numpy())
    predictions.to_csv(output/'test_predictions.csv',index=False)
    report.to_csv(output/'test_classification_report.csv')
    save_confusion_matrix(matrix,CLASSES,output/'test_confusion_matrix.png')
    result={"selected_treatment":"T06","final_seed":int(config["experiment"]["seed"]),
        "train_images":len(train),"validation_images":len(val),"test_images":len(test),
        "epochs_executed":len(hist),"best_epoch":int(hist.val_loss.idxmin())+1,
        "training_seconds":elapsed,"validation_loss":float(val_loss),
        "validation_accuracy":float(val_accuracy),"validation_macro_f1":val_metrics["macro_f1"],
        "test_loss":float(test_loss),"test_accuracy":float(test_accuracy),
        "test_macro_f1":scores["macro_f1"],"test_weighted_f1":scores["weighted_f1"],
        "test_macro_precision":scores["macro_precision"],"test_macro_recall":scores["macro_recall"],
        "tensorflow_version":tf.__version__,"python_version":platform.python_version()}
    (output/'metrics.json').write_text(json.dumps(result,indent=2))
    (output/'evaluation_manifest.json').write_text(json.dumps({"state":"completed","test_evaluations":1,
       "selected_treatment":"T06","final_seed":config["experiment"]["seed"],
       "checkpoint_sha256":sha(model_path),"test_split_sha256":sha(root/config["paths"]["test_csv"]),
       "metrics_sha256":sha(output/'metrics.json')},indent=2))
    print(json.dumps(result,indent=2))
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--spec",default="/workspace/configs/final_model.yaml")
    args=parser.parse_args()
    run(args.spec)
'''
(r/'src/final_evaluation.py').write_text(source)
ast.parse(source)
def md(s):return {'cell_type':'markdown','metadata':{},'source':s.strip().splitlines(True)}
def code(s):return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':s.strip().splitlines(True)}
nb={'cells':[
md('''# 12 - Final MobileNetV2 Evaluation (T06)

**One final training, one held-out test evaluation.** The selected treatment is fixed at LR 0.001, dropout 0.2, strong augmentation, frozen MobileNetV2 backbone. A new predefined seed (`12107`) is used. The best checkpoint is selected using validation loss; test results never influence selection.

Run this notebook **only once**. The runner refuses to overwrite existing final artifacts.'''),
md('''## 1. Preflight: selected treatment and confirmation gate'''),
code('''from pathlib import Path
import json
import yaml
import pandas as pd
import tensorflow as tf

ROOT=Path("/workspace")
SPEC=ROOT/"configs/final_model.yaml"
spec=yaml.safe_load(SPEC.read_text())
recommendation=json.loads(Path(spec["recommendation_file"]).read_text())
confirmation=json.loads(Path(spec["confirmation_summary"]).read_text())
assert recommendation["selected_treatment"]=="T06"
assert confirmation["ready_for_final_test"] is True
assert tf.config.list_physical_devices("GPU")
print("Selected treatment:",recommendation["selected_treatment"])
print("Confirmation accepted:",confirmation["ready_for_final_test"])
print("Final seed:",spec["final_seed"])
print("GPU:",tf.config.list_physical_devices("GPU"))'''),
md('''## 2. One-time execution guard'''),
code('''OUTPUT=Path(spec["output_dir"])
MODEL=Path(spec["model_dir"])/"mobilenetv2_t06.keras"
assert not OUTPUT.exists(), f"Final evaluation directory already exists: {OUTPUT}"
assert not MODEL.exists(), f"Final model already exists: {MODEL}"
print("One-time final evaluation has not yet been executed.")'''),
md('''## 3. Execute the final model training and held-out test evaluation

**This cell accesses the test set exactly once.** Do not rerun it after any failure or success without investigating the evaluation manifest and preserving the existing artifacts.'''),
code('''!cd /workspace && python -m src.final_evaluation --spec /workspace/configs/final_model.yaml'''),
md('''## 4. Inspect final metrics and evaluation manifest'''),
code('''metrics=json.loads((OUTPUT/"metrics.json").read_text())
manifest=json.loads((OUTPUT/"evaluation_manifest.json").read_text())
assert manifest["state"]=="completed"
assert manifest["test_evaluations"]==1
assert metrics["test_images"]==379
print(json.dumps(metrics,indent=2))
print(json.dumps(manifest,indent=2))'''),
md('''## 5. Inspect per-class performance and predictions'''),
code('''report=pd.read_csv(OUTPUT/"test_classification_report.csv",index_col=0)
predictions=pd.read_csv(OUTPUT/"test_predictions.csv")
assert len(predictions)==379
assert predictions["filepath"].is_unique
assert report.loc["macro avg","f1-score"]==report.loc["macro avg","f1-score"]
display(report)
display(predictions.head())
from IPython.display import Image, display as show
show(Image(filename=str(OUTPUT/"test_confusion_matrix.png")))'''),
md('''## 6. Descriptive comparison and reporting notes'''),
code('''doe=pd.read_csv(ROOT/"data/doe/doe_analysis_dataset.csv")
t06=doe.loc[doe.treatment_id=="T06","validation_macro_f1"]
confirm=pd.read_csv(spec["confirmation_registry"])
comparison=pd.DataFrame([
 {"phase":"DoE T06 validation","mean_macro_f1":t06.mean(),"std_macro_f1":t06.std(ddof=1),"n":len(t06)},
 {"phase":"Confirmation validation","mean_macro_f1":confirm.validation_macro_f1.mean(),"std_macro_f1":confirm.validation_macro_f1.std(ddof=1),"n":len(confirm)},
 {"phase":"Final held-out test","mean_macro_f1":metrics["test_macro_f1"],"std_macro_f1":float("nan"),"n":1},
])
display(comparison)
print("The test value is a single held-out evaluation, not a mean over training seeds.")
print("Do not retune hyperparameters based on test performance.")'''),
md('''## Exit criteria

- The confirmation gate was passed before test access.
- The final seed and T06 configuration were predeclared.
- The checkpoint was chosen using validation loss.
- `evaluation_manifest.json` records one completed test evaluation.
- Metrics, predictions, per-class report, confusion matrix, and model checkpoint are preserved.
- Do not run another final training based on test results. Next: update the Model Card, Dataset Card, and Milestone 2 report.''')
], 'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}},'nbformat':4,'nbformat_minor':5}
(r/'notebooks/12_final_model_evaluation.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
with zipfile.ZipFile('/mnt/data/milestone2_final_evaluation_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in r.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(r))
print('created')
