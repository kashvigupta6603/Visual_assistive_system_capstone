import torch
import clip
from PIL import Image


class CLIPVerifier:
    """
    Checks whether a detection crop really looks like its YOLO label.

    BUG FIXED: the original code ran softmax over a single text prompt,
    which always returns 1.0, so the ``clip_score > 0.25`` gate in
    main.py never rejected anything.  The label is now compared against
    neutral distractor prompts so the probability is meaningful.

    NOTE: not exercised in this review environment (CLIP weights are not
    available here).  Threshold 0.25 is unvalidated; it is off by default
    in ``assistive.config`` (use_clip_verifier=False).
    """

    DISTRACTORS = (
        "a photo of something else",
        "a blurry photo",
        "an empty background",
    )

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)

    def verify_crop(self, crop, label):
        image = Image.fromarray(crop)
        image = self.preprocess(image).unsqueeze(0).to(self.device)

        prompts = [f"a photo of a {label}", *self.DISTRACTORS]
        text = clip.tokenize(prompts).to(self.device)

        with torch.no_grad():
            logits_per_image, _ = self.model(image, text)
            probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]

        return float(probs[0])
