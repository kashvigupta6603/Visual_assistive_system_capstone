"""MiDaS monocular depth (relative inverse depth: larger value = nearer).

First use downloads the model through torch.hub from GitHub (internet needed ONCE; it is
cached under ~/.cache/torch/hub afterwards).  ``trust_repo=True`` is required, otherwise
torch may wait for keyboard confirmation, which hangs a server.
"""
import cv2


class DepthEstimator:

    def __init__(self, device=None, model_type="MiDaS_small"):
        import torch

        self.torch = torch
        self.device = device if device and device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Depth using device: {self.device}")

        def hub(name, *a):
            try:
                return torch.hub.load("intel-isl/MiDaS", name, *a, trust_repo=True)
            except TypeError:                       # very old torch without trust_repo
                return torch.hub.load("intel-isl/MiDaS", name, *a)

        self.model = hub(model_type)
        self.model.to(self.device)
        self.model.eval()
        transforms = hub("transforms")
        self.transform = transforms.small_transform if model_type == "MiDaS_small" else transforms.dpt_transform

    def estimate(self, frame):
        """Raw MiDaS map (arbitrary scale, NOT 0..1) with the same height/width as ``frame``."""
        torch = self.torch
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        batch = self.transform(img).to(self.device)

        with torch.no_grad():
            pred = self.model(batch)
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=img.shape[:2], mode="bicubic", align_corners=False
            ).squeeze()
        return pred.cpu().numpy()
