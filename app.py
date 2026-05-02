import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image

# 1. Define the model ID from Hugging Face
# You can search for more at huggingface.co/models?pipeline_tag=image-classification&search=gender
model_id = "rizvandwiki/gender-classification"

# 2. Manually load the processor and the model
processor = AutoImageProcessor.from_pretrained(model_id)
model = AutoModelForImageClassification.from_pretrained(model_id)

# 3. Load and preprocess your image
image_path = "middleagedMan.jpg"
image = Image.open(image_path).convert("RGB")

# Preprocess: Resizes, normalizes, and converts image to the required tensor format
inputs = processor(images=image, return_tensors="pt")

# 4. Perform Inference
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits

# 5. Process the results (Softmax converts raw logits to probabilities)
probabilities = torch.nn.functional.softmax(logits, dim=-1)
top_prob, top_idx = torch.max(probabilities, dim=-1)

# Map index to label using the model's internal config
label = model.config.id2label[top_idx.item()]

print(f"Predicted Gender: {label}")
print(f"Confidence: {top_prob.item():.2%}")
