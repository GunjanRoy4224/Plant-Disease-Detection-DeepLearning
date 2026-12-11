import argparse, csv, json, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from config import CFG
from datasets import load_split, make_loaders
from models import build_model
from metrics import classification_metrics, plot_history

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def run_experiment(model_name, representation, split, batch_size, workers):
    seed_everything(CFG.SEED)
    device=torch.device(CFG.DEVICE)
    datasets, split_path=load_split(split,representation)
    loaders=make_loaders(datasets,batch_size,workers)
    model=build_model(model_name,CFG.NUM_CLASSES,pretrained=True).to(device)
    if device.type=="cuda":
        model=model.to(memory_format=torch.channels_last)
    criterion=nn.CrossEntropyLoss()
    optimizer=AdamW(model.parameters(),lr=CFG.LEARNING_RATE,weight_decay=CFG.WEIGHT_DECAY)
    scheduler=ReduceLROnPlateau(optimizer,mode="max",factor=CFG.LR_FACTOR,patience=CFG.LR_PATIENCE)
    scaler=torch.amp.GradScaler("cuda",enabled=(device.type=="cuda" and CFG.AMP))
    run_id=f"{model_name}_{representation}_{split}_seed{CFG.SEED}"
    ckpt_dir=CFG.CHECKPOINT_DIR/run_id; result_dir=CFG.RESULTS_DIR/run_id
    ckpt_dir.mkdir(parents=True,exist_ok=True); result_dir.mkdir(parents=True,exist_ok=True)
    best_f1=-1.0; best_epoch=0; stale=0; history=[]; start=time.perf_counter()
    for epoch in range(1,CFG.EPOCHS+1):
        epoch_start=time.perf_counter()
        model.train(); train_loss_sum=0.; train_correct=0; train_count=0
        for images,labels,_ in tqdm(loaders["train"],desc=f"{run_id} train {epoch}/{CFG.EPOCHS}",leave=False):
            images=images.to(device,non_blocking=True); labels=labels.to(device,non_blocking=True)
            if device.type=="cuda": images=images.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=(device.type=="cuda" and CFG.AMP)):
                logits=model(images); loss=criterion(logits,labels)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            bs=labels.size(0); train_loss_sum += loss.detach().item()*bs
            train_correct += (logits.detach().argmax(1)==labels).sum().item(); train_count += bs
        train_loss=train_loss_sum/max(1,train_count); train_acc=train_correct/max(1,train_count)

        model.eval(); val_loss_sum=0.; val_count=0; y_true=[]; y_pred=[]
        with torch.inference_mode():
            for images,labels,_ in tqdm(loaders["val"],desc="validation",leave=False):
                images=images.to(device,non_blocking=True); labels=labels.to(device,non_blocking=True)
                if device.type=="cuda": images=images.contiguous(memory_format=torch.channels_last)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=(device.type=="cuda" and CFG.AMP)):
                    logits=model(images); loss=criterion(logits,labels)
                val_loss_sum += loss.item()*labels.size(0); val_count += labels.size(0)
                y_true.extend(labels.cpu().tolist()); y_pred.extend(logits.argmax(1).cpu().tolist())
        val_loss=val_loss_sum/max(1,val_count)
        m=classification_metrics(y_true,y_pred)
        scheduler.step(m["macro_f1"])
        lr=optimizer.param_groups[0]["lr"]
        duration=time.perf_counter()-epoch_start
        record={"epoch":epoch,"train_loss":train_loss,"train_accuracy":train_acc,
                "val_loss":val_loss,"val_accuracy":m["accuracy"],"val_macro_f1":m["macro_f1"],
                "val_macro_precision":m["macro_precision"],"val_macro_recall":m["macro_recall"],
                "learning_rate":lr,"epoch_duration_seconds":duration}
        history.append(record)
        print(json.dumps(record))
        if m["macro_f1"] > best_f1 + 1e-6:
            best_f1=m["macro_f1"]; best_epoch=epoch; stale=0
            torch.save({"model_state_dict":model.state_dict(),"model_name":model_name,
                "representation":representation,"split":split,"class_names":CFG.CLASSES,
                "class_to_idx":CFG.CLASS_TO_IDX,"image_size":CFG.IMAGE_SIZE,
                "best_epoch":epoch,"best_val_macro_f1":best_f1,"seed":CFG.SEED,
                "pretrained":"ImageNet","batch_size":batch_size},ckpt_dir/"best_model.pth")
        else: stale += 1
        with open(result_dir/"epoch_history.csv","w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
        (result_dir/"epoch_history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
        if CFG.EARLY_STOPPING_PATIENCE and epoch>=CFG.MIN_EPOCHS and stale>=CFG.EARLY_STOPPING_PATIENCE:
            print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}, macro-F1={best_f1:.5f}")
            break
    total=time.perf_counter()-start
    summary={"run_id":run_id,"model":model_name,"representation":representation,"split":split,
             "best_epoch":best_epoch,"best_val_macro_f1":best_f1,"epochs_completed":len(history),
             "total_training_seconds":total,"batch_size":batch_size,"workers":workers,
             "split_file":str(split_path)}
    (result_dir/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    plot_history(history,result_dir,run_id)
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=CFG.MODELS,required=True)
    p.add_argument("--representation",choices=CFG.REPRESENTATIONS,required=True)
    p.add_argument("--split",choices=tuple(CFG.SPLIT_FILES),required=True)
    p.add_argument("--batch-size",type=int,default=CFG.BATCH_SIZE)
    p.add_argument("--workers",type=int,default=CFG.NUM_WORKERS)
    a=p.parse_args()
    print(run_experiment(a.model,a.representation,a.split,a.batch_size,a.workers))

if __name__=="__main__":
    main()
