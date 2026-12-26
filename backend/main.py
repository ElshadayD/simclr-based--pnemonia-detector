import base64, io, threading
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet50

REPO, FILE = "Elshaday/SimCLR_medical_image_classification", "linear_eval_simclr_cxr.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PRE = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
lock, model = threading.Lock(), None

class PartialFineTuneModel(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        b = resnet50(weights=None)
        b.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        b.maxpool, b.fc = nn.Identity(), nn.Identity()
        self.backbone, self.classifier = b, nn.Linear(2048, num_classes)
    def forward(self, x):
        return self.classifier(self.backbone(x))

def get_model():
    global model
    if model is None:
        ck = torch.load(hf_hub_download(REPO, FILE), map_location="cpu", weights_only=True)
        ck = ck.get("state_dict", ck)
        if ck and all(k.startswith("module.") for k in ck):
            ck = {k.removeprefix("module."): v for k, v in ck.items()}
        m = PartialFineTuneModel()
        m.load_state_dict(ck)
        model = m.to(DEVICE).eval()
    return model

def heatmap(cam):
    rgb = np.stack([np.clip(1.5 - np.abs(4 * cam - k), 0, 1) for k in (3, 2, 1)], -1)
    buf = io.BytesIO()
    Image.fromarray((rgb * 255).astype(np.uint8)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

app = FastAPI()

@app.get("/api/health")
def health():
    try:
        with lock: get_model()
        return {"ready": True, "device": DEVICE}
    except Exception as e:
        raise HTTPException(503, f"Model loading failed: {e}")

@app.post("/api/predict")
def predict(file: UploadFile = File(...), tta: bool = Form(False), cam: bool = Form(True)):
    raw = file.file.read(10_000_001)
    if len(raw) > 10_000_000: raise HTTPException(400, "Image is larger than 10 MB.")
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Not a readable image. Use PNG or JPEG.")
    with lock:
        m, x, acts, cams = get_model(), PRE(image).unsqueeze(0).to(DEVICE), [], {}
        hook = m.backbone.layer4.register_forward_hook(lambda _m, _i, o: acts.append(o))
        try:
            with torch.set_grad_enabled(cam):
                logits = m(x)
        finally:
            hook.remove()  # removed before the mirrored pass
        probs = logits.softmax(1)[0].detach()
        if tta:
            with torch.no_grad():
                probs = (probs + m(x.flip(3)).softmax(1)[0]) / 2
        if cam:
            for i, name in enumerate(("normal", "pneumonia")):
                g = torch.autograd.grad(logits[0, i], acts[0], retain_graph=True)[0]
                c = F.relu((g.mean((2, 3), keepdim=True) * acts[0]).sum(1, keepdim=True))
                c = F.interpolate(c, (224, 224), mode="bilinear", align_corners=False)[0, 0]
                c = c - c.min()
                cams[name] = heatmap((c / (c.max() + 1e-8)).detach().cpu().numpy())
    return {"normal": float(probs[0]), "pneumonia": float(probs[1]), "cams": cams}

static = Path(__file__).parent / "static"
if static.exists(): app.mount("/", StaticFiles(directory=static, html=True))
