import gradio as gr
import speech_recognition as sr
from pydub import AudioSegment

from llm_model import generate_text
from image_model import generate_image

OUTPUT_FILE = "result.wav"


def process_audio(input_file):
    if input_file is None:
        raise gr.Error("Record or upload some audio first.")

    # Convert the MP3 (or other format) to WAV
    sound = AudioSegment.from_file(input_file)
    sound.export(OUTPUT_FILE, format="wav")

    recognizer = sr.Recognizer()
    with sr.AudioFile(OUTPUT_FILE) as source:
        audio = recognizer.record(source)

    try:
        text = recognizer.recognize_google(audio)
    except sr.UnknownValueError:
        raise gr.Error("Speech not understood. Try speaking more clearly.")
    except sr.RequestError as e:
        raise gr.Error(f"Speech API error: {e}")

    return text, generate_text(text)


def process_text(text):
    if not text.strip():
        raise gr.Error("Type some text first.")

    return generate_text(text)


def process_image(prompt):
    if not prompt.strip():
        raise gr.Error("Describe the image you want first.")

    return generate_image(prompt)


with gr.Blocks(title="Multi_Model_Generator") as demo:
    gr.Markdown("# Multi_Model_Generator")

    choice = gr.Radio(["Text📝", "Audio🎤", "Image🖼️"], value="Text", label="Choose input type")

    with gr.Column(visible=True) as text_section:
        text_input = gr.Textbox(label="Your text", lines=3)
        text_button = gr.Button("Generate", variant="primary")
        text_output = gr.Textbox(label="GPT-2 response", lines=6)

        text_button.click(process_text, inputs=text_input, outputs=text_output)

    with gr.Column(visible=False) as audio_section:
        audio_input = gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="Your audio",
        )
        audio_button = gr.Button("Generate", variant="primary")
        transcript_output = gr.Textbox(label="Transcription")
        audio_output = gr.Textbox(label="GPT-2 response", lines=6)

        audio_button.click(
            process_audio,
            inputs=audio_input,
            outputs=[transcript_output, audio_output],
        )

    with gr.Column(visible=False) as image_section:
        image_input = gr.Textbox(label="Describe the image", lines=3)
        image_button = gr.Button("Generate image", variant="primary")
        image_output = gr.Image(label="Generated image")

        image_button.click(process_image, inputs=image_input, outputs=image_output)

    def show_section(selected):
        return (
            gr.update(visible=selected == "Text📝"),
            gr.update(visible=selected == "Audio🎤"),
            gr.update(visible=selected == "Image🖼️"),
        )

    choice.change(show_section, inputs=choice, outputs=[text_section, audio_section, image_section])

if __name__ == "__main__":
    demo.launch()