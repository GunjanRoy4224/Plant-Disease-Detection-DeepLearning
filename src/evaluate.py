import argparse, json
from pathlib import Path
import torch
import pandas as pd
from sklearn.metrics import classification_report
from config import CFG
from datasets import load_split, make_loaders
from models import build_model
from metrics import classification_metrics, plot_confusion_matrix

def evaluate(checkpoint, partition="test", batch_size=64, workers=2):
    device=torch.device(CFG.DEVICE)
    ckpt=torch.load(checkpoint,map_location="cpu",weights_only=False)
    if ckpt.get("class_names") != CFG.CLASSES:
        raise ValueError("Checkpoint class order does not match current 38-class mapping.")
    datasets, _=load_split(ckpt["split"],ckpt["representation"])
    loader=make_loaders(datasets,batch_size,workers)[partition]
    model=build_model(ckpt["model_name"],CFG.NUM_CLASSES,pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"]); model.to(device).eval()
    ys=[]; ps=[]
    with torch.inference_mode():
        for x,y,_ in loader:
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=(device.type=="cuda" and CFG.AMP)):
                logits=model(x)
            ys.extend(y.cpu().tolist()); ps.extend(logits.argmax(1).cpu().tolist())
    result=classification_metrics(ys,ps)
    out=CFG.RESULTS_DIR/Path(checkpoint).parent.name/"evaluation"; out.mkdir(parents=True,exist_ok=True)
    (out/f"{partition}_metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    pd.DataFrame(result["classification_report"]).T.to_csv(out/f"{partition}_per_class.csv")
    plot_confusion_matrix(result["confusion_matrix"],out/f"{partition}_confusion_matrix.png")
    print({k:v for k,v in result.items() if k not in ("confusion_matrix","classification_report")})
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",required=True)
    p.add_argument("--partition",choices=("val","test"),default="test")
    p.add_argument("--batch-size",type=int,default=64); p.add_argument("--workers",type=int,default=2)
    a=p.parse_args(); evaluate(a.checkpoint,a.partition,a.batch_size,a.workers)
