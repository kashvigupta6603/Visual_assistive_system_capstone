from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image
import torch

class VQAModel:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
        self.model = BlipForQuestionAnswering.from_pretrained(
            "Salesforce/blip-vqa-base"
        ).to(self.device)

    def answer(self, frame, question, scene_data=None):
        image = Image.fromarray(frame)

        # 🔥 ADD CONTEXT FROM YOUR PIPELINE
        context = ""
        if scene_data:
            for obj in scene_data:
                context += f"{obj['object']} is {obj['distance']} at {obj['position']}. "

        # combine question + context
        full_question = context + question

        inputs = self.processor(image, full_question, return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs)

        answer = self.processor.decode(out[0], skip_special_tokens=True)
        return answer