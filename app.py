import os
import time
import gradio as gr
from PIL import Image
from gradio_client import Client as GradioClient
from google import genai
from google.genai import types

# 1. Setup — Reads your hidden keys safely from Render Environment Variables!
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
flux_dev = GradioClient("black-forest-labs/FLUX.1-dev", token=os.environ.get("HF_TOKEN"))
flux_fast = GradioClient("black-forest-labs/FLUX.1-schnell", token=os.environ.get("HF_TOKEN"))

MODEL = next(
    m.name for m in client.models.list()
    if "flash" in m.name and "2.5" not in m.name and "image" not in m.name
    and "generateContent" in (m.supported_actions or [])
)

# 2. Lifelike 28-Step FLUX.1-dev Image Generator
generated_images = []

def create_image(detailed_prompt: str) -> str:
    """Generates a lifelike, high-detail image using 28-step FLUX.1-dev."""
    enhanced_prompt = (
        f"Candid natural photograph of {detailed_prompt}, shot on 35mm lens, "
        "warm daylight, natural skin texture, authentic candid expression, shallow depth of field"
    )
    try:
        result = flux_dev.predict(
            prompt=enhanced_prompt,
            seed=0,
            randomize_seed=True,
            width=1024,
            height=1024,
            guidance_scale=3.5,
            num_inference_steps=28,
            api_name="/infer"
        )
        img_path = result[0] if isinstance(result, (list, tuple)) else result
        generated_images.append(Image.open(img_path))
        return "Lifelike 28-step FLUX.1-dev image created and displayed."
    except Exception:
        try:
            result = flux_fast.predict(
                prompt=enhanced_prompt,
                seed=0,
                randomize_seed=True,
                width=1024,
                height=1024,
                num_inference_steps=4,
                api_name="/infer"
            )
            img_path = result[0] if isinstance(result, (list, tuple)) else result
            generated_images.append(Image.open(img_path))
            return "High-resolution FLUX image created and displayed."
        except Exception as e:
            return f"Image generation error: {e}"

# 3. Orbit's Brain
chat = client.chats.create(
    model=MODEL,
    config=types.GenerateContentConfig(
        system_instruction=(
            "You are Orbit, a smart, friendly AI that chats, explains screenshots and videos, "
            "and creates realistic, lifelike images. Whenever a user asks to draw, generate, "
            "or make an image, always call create_image and rewrite their request into a vivid, "
            "natural photograph description with authentic human expressions, open eyes, "
            "accurate hands, and warm natural lighting."
        ),
        tools=[create_image]
    )
)

# 4. Video Uploader
def load_video(path):
    video = client.files.upload(file=path)
    while video.state.name == "PROCESSING":
        time.sleep(2)
        video = client.files.get(name=video.name)
    return video

# 5. Streaming Chat Brain
def reply(message, history):
    generated_images.clear()
    text = (message.get("text") or "").strip()
    files = message.get("files") or []

    contents = [
        load_video(f) if f.lower().endswith((".mp4", ".mov", ".webm", ".avi", ".mkv")) else Image.open(f)
        for f in files
    ]
    contents.append(text or "Explain what is in this file clearly.")

    partial_text = ""
    for chunk in chat.send_message_stream(contents):
        if generated_images:
            yield gr.Image(value=generated_images[-1])
            return
        if chunk.text:
            partial_text += chunk.text
            yield partial_text

# 6. Launch Orbit
orbit_theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="sky",
    neutral_hue="slate"
)

gr.ChatInterface(
    fn=reply,
    multimodal=True,
    title="✦ Orbit AI",
    description="Chat live, paste a screenshot (Ctrl + V), attach a photo or video, or ask me to create a lifelike image!",
    examples=[
        {"text": "Make a realistic photo of a boy eating a burger at an outdoor cafe"},
        {"text": "Draw a cute 3D animated robot holding a skateboard"},
        {"text": "Explain what is in this screenshot in 3 simple bullet points"}
    ]
).launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000)),
    theme=orbit_theme,
    pwa=True
)
