
import torch
from diffusers import AutoPipelineForText2Image
import time

MODEL = "segmind/tiny-sd"

device = "cuda" if torch.cuda.is_available() else "cpu"

pipe = None


def load_model():
    global pipe

    if pipe is None:
        print("Loading image generation model...")

        dtype = torch.float16 if device == "cuda" else torch.float32

        pipe = AutoPipelineForText2Image.from_pretrained(
            MODEL,
            torch_dtype=dtype
        ).to(device)

        print("Image model loaded successfully!")

    return pipe


def generate_image(prompt):

    start = time.time()

    model = load_model()

    image = model(
        prompt=prompt,
        num_inference_steps=4,
        guidance_scale=7.5
    ).images[0]

    end = time.time()

    print(f"Image generation time: {end-start:.2f} seconds")

    return image
