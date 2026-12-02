## Prototype Development for Image Captioning Using the BLIP Model and Gradio Framework

### AIM:
To design and deploy a prototype application for image captioning by utilizing the BLIP image-captioning model and integrating it with the Gradio UI framework for user interaction and evaluation.

### PROBLEM STATEMENT:

Develop an interactive image-captioning application that accepts an image as input, processes it using the pretrained BLIP model, and generates a meaningful textual description of the image. The application should provide a simple user interface using Gradio for easy interaction and evaluation.

### DESIGN STEPS:

#### STEP 1:
Install the necessary Python packages such as transformers, torch, Pillow, and gradio. Import the BLIP processor and model from the Transformers library.
#### STEP 2:
Load the pretrained BLIP image-captioning model and its processor. The uploaded image is converted into the required format and passed to the BLIP model for caption generation.
#### STEP 3:
Create a Gradio interface with an image-upload component and a text output component. When the user uploads an image, the BLIP model generates a caption, which is displayed in the output box.
### PROGRAM:
## Megala M S
## 212225040230
```
import torch
import gradio as gr
from transformers import BlipProcessor, BlipForConditionalGeneration

# Step 1: Load BLIP model
model_name = "Salesforce/blip-image-captioning-base"

processor = BlipProcessor.from_pretrained(model_name)
model = BlipForConditionalGeneration.from_pretrained(model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

print("BLIP Model Loaded Successfully!")

# Step 2: Define image captioning function
def generate_caption(image):

    if image is None:
        return "Please upload an image!"

    image = image.convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=50
        )

    caption = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption

print("Caption function created successfully!")

# Step 3: Create Gradio interface
demo = gr.Interface(
    fn=generate_caption,
    inputs=gr.Image(type="pil", label="Upload Image"),
    outputs=gr.Textbox(label="Generated Caption"),
    title="AI Image Caption Generator",
    description="Upload an image to generate a caption using BLIP."
)

# Step 4: Launch application
demo.launch(
    share=True,
    debug=True
)
```

### OUTPUT:
<img width="1177" height="635" alt="image" src="https://github.com/user-attachments/assets/f143e45e-02a7-415f-a4ca-733d43cea3ef" />

<img width="1341" height="120" alt="image" src="https://github.com/user-attachments/assets/e8e1ebd2-7af9-4f54-9f8c-3da4a6e7b0d0" />


### RESULT:
The prototype image-captioning application was successfully developed using the BLIP pretrained model and Gradio framework. The application accepts an image through the Gradio interface and automatically generates a meaningful textual caption. Thus, the proposed system provides a simple and interactive solution for demonstrating AI-based image captioning.
