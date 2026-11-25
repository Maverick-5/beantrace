"""Use optional checkpoints in intake: a defect model from beantrace-train and a grade model from beantrace-public."""

import hashlib
from pathlib import Path

import cv2
from PIL import Image

from .classes import AREA_STAGE, BEAN_MODEL_CLASSES, CLASS_NAMES, GRADE_CLASSES
from .grade import split_label
from .segment import square_pad

# Bean-check models the apps can show: green grade only, or green and roasted.
BEAN_CHECK_CLASSES = {"grade": set(GRADE_CLASSES), "bean": set(BEAN_MODEL_CLASSES)}


def area_call(probs: dict[str, float], area: str | None = None) -> tuple[str | None, float | None]:
    """The top (class, probability), limited to the classes of one area.

    Gives no call when most of the probability lies outside the area, so a
    photo filed under the wrong area is flagged instead of forced into a
    class. The probability is not rescaled to the area: a model torn between
    green and roasted stays unsure.
    """
    if area is not None:
        probs = {k: p for k, p in probs.items() if split_label(k)[0] == AREA_STAGE[area]}
        if sum(probs.values()) < 0.5:
            return None, None
    label = max(probs, key=probs.get)
    return label, float(probs[label])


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
                batch = [self.transform(crop_image(bean)) for bean in beans[offset : offset + 32]]
                indices = self.model(torch.stack(batch)).argmax(1).tolist()
                labels.extend(self.labels[i] for i in indices)
        return labels


def crop_image(bean) -> Image.Image:
    """The 224 px square RGB crop that intake shows and exports for a detected bean."""
    crop = cv2.resize(square_pad(bean.image), (224, 224), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


class GradeModel:
    """Advisory green-bean grade (premium, peaberry, longberry, defect) from a USK-Coffee checkpoint.

    Its classes are not BeanTrace defect labels, so intake shows them beside
    the reviewer's choice and never pre-selects a label from them.
    """

    def __init__(self, path: Path):
        from .public import PublicModel

        self.model = PublicModel(path)
        if set(self.model.labels) != BEAN_CHECK_CLASSES.get(self.model.target):
            raise ValueError("Choose a grade or bean checkpoint trained with beantrace-public")
        self.labels = self.model.labels
        self.version = self.model.version

    def __call__(self, beans, area=None) -> list[tuple[str | None, float | None]]:
        """Return the top (grade, probability) for each bean, limited to one area when given."""
        if not beans:
            return []
        return [area_call(probs, area) for probs in self.model([crop_image(bean) for bean in beans])]


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class OnnxGradeModel:
    """The grade model exported to ONNX and run with OpenCV's DNN module, so the hosted app needs no PyTorch.

    Expects `<name>.onnx` with a `<name>.json` beside it holding the classes,
    image size and version written by export_onnx.
    """

    def __init__(self, path: Path):
        import json

        import numpy as np

        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        if set(meta["classes"]) != BEAN_CHECK_CLASSES.get(meta.get("target")):
            raise ValueError("Choose a grade or bean model exported with beantrace-public export")
        self.labels = list(meta["classes"])
        self.size = int(meta["image_size"])
        self.version = meta["version"]
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self._mean = np.array(MEAN, np.float32).reshape(1, 1, 3)
        self._std = np.array(STD, np.float32).reshape(1, 1, 3)

    def _tensor(self, bean):
        import numpy as np

        crop = cv2.resize(square_pad(bean.image), (self.size, self.size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return ((rgb - self._mean) / self._std).transpose(2, 0, 1)

    def probabilities(self, beans):
        import numpy as np

        rows = []
        for offset in range(0, len(beans), 32):
            batch = np.stack([self._tensor(b) for b in beans[offset : offset + 32]]).astype(np.float32)
            self.net.setInput(batch)
            logits = self.net.forward().reshape(len(batch), -1)
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            rows.extend((exp / exp.sum(axis=1, keepdims=True)).tolist())
        return rows

    def __call__(self, beans, area=None) -> list[tuple[str | None, float | None]]:
        rows = self.probabilities(beans) if beans else []
        return [area_call(dict(zip(self.labels, probs, strict=True)), area) for probs in rows]
