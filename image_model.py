import torch
from diffusers import AutoPipelineForText2Image
import time

start = time.process_time()

MODEL = "segmind/tiny-sd"
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = None


def generate_image(prompt):
    global pipe

    # Load the model only on first use, so the app starts quickly
    if pipe is None:
        dtype = torch.float16 if device == "cuda" else torch.float32
        pipe = AutoPipelineForText2Image.from_pretrained(MODEL, torch_dtype=dtype).to(device)

    return pipe(prompt=prompt, num_inference_steps=4, guidance_scale=7.5).images[0]

end=time.process_time()
print(f"processtime{end-start:.2f}")