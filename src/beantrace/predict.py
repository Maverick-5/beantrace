"""Use an optional defect checkpoint produced by beantrace-train."""

import hashlib
from pathlib import Path

import cv2
from PIL import Image

from .classes import CLASS_NAMES
from .segment import square_pad


class DefectModel:
    def __init__(self, path: Path):
        import torch

        from .train import build_model, build_transforms

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        self.labels = checkpoint["classes"]
        if config["target"] != "label" or not self.labels or not set(self.labels) <= set(CLASS_NAMES):
            raise ValueError("Choose a defect classification checkpoint for intake")
        self.model = build_model(config["model"], len(self.labels), pretrained=False)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        _, self.transform = build_transforms(config["image_size"])
        self.version = f"{config['model']} / {hashlib.sha256(path.read_bytes()).hexdigest()[:12]}"

    def __call__(self, beans):
        import torch

        labels = []
        with torch.inference_mode():
            for offset in range(0, len(beans), 32):
                batch = []
                for bean in beans[offset : offset + 32]:
                    crop = cv2.resize(square_pad(bean.image), (224, 224), interpolation=cv2.INTER_AREA)
                    batch.append(self.transform(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
                indices = self.model(torch.stack(batch)).argmax(1).tolist()
                labels.extend(self.labels[i] for i in indices)
        return labels
