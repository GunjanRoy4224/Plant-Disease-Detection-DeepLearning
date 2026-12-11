from pathlib import Path
import torch
from PIL import Image
from config import CFG
from models import build_model
from transforms import get_transforms

class DiseasePredictor:
    def __init__(self, checkpoint):
        self.device=torch.device(CFG.DEVICE)
        ckpt=torch.load(checkpoint,map_location="cpu",weights_only=False)
        if ckpt.get("class_names") != CFG.CLASSES:
            raise ValueError("Checkpoint class order does not match this application.")
        self.model=build_model(ckpt["model_name"],CFG.NUM_CLASSES,pretrained=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()
        self.transform=get_transforms(ckpt["representation"],train=False)
        self.classes=ckpt["class_names"]
        self.representation=ckpt["representation"]

    def predict(self, image, top_k=5):
        if isinstance(image,(str,Path)):
            with Image.open(image) as im: image=im.convert("RGB")
        else: image=image.convert("RGB")
        x=self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits=self.model(x)
            probs=torch.softmax(logits.float(),dim=1)[0]
        k=max(1,min(int(top_k),len(self.classes)))
        values,indices=torch.topk(probs,k)
        return [{"class_name":self.classes[i],"confidence":float(v)} for v,i in zip(values.cpu(),indices.cpu())]
