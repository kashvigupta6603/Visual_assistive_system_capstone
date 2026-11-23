"""
Optional check that a detection crop really looks like its YOLO label (off by default).

Uses Hugging Face ``transformers`` CLIP (no git install needed).  BUG FIXED from the first
version: it applied softmax over ONE text prompt, which is always 1.0, so nothing was ever
rejected.  The label is now compared against neutral distractor prompts.
Needs a ~600 MB download on first use.  Threshold 0.25 is unvalidated.
"""
import numpy as np


class CLIPVerifier:
    DISTRACTORS = ("a photo of something else", "a blurry photo", "an empty background")

    def __init__(self, model_name="openai/clip-vit-base-patch32", device=None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device if device and device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def verify_crop(self, crop_bgr, label):
        """Probability (0..1) that the crop shows ``label`` rather than a distractor."""
        from PIL import Image

        rgb = np.ascontiguousarray(crop_bgr[:, :, ::-1])          # BGR -> RGB
        prompts = [f"a photo of a {label}", *self.DISTRACTORS]
        inputs = self.processor(text=prompts, images=Image.fromarray(rgb), return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            logits = self.model(**inputs).logits_per_image
            probs = logits.softmax(dim=-1).cpu().numpy()[0]
        return float(probs[0])
