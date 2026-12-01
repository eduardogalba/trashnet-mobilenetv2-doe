"""One-time final training and held-out test evaluation for frozen T06."""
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
