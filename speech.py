import speech_recognition as sr
from pydub import AudioSegment
import os
import tempfile

def speech_to_text(input_file):

    try:
    
        sound = AudioSegment.from_file(input_file)

        
        sound = sound.set_channels(1)
        sound = sound.set_frame_rate(16000)

    
        with tempfile.NamedTemporaryFile(
            suffix=".wav", delete=False
        ) as temp:
            output_file = temp.name

        
        sound.export(output_file, format="wav")

        
        recognizer = sr.Recognizer()

        with sr.AudioFile(output_file) as source:
            audio = recognizer.record(source)

        text = recognizer.recognize_google(audio)

        return text

    except sr.UnknownValueError:
        return "Speech not understood."

    except sr.RequestError as e:
        return f"API Error: {e}"

    except Exception as e:
        return f"Error: {e}"

    finally:
        if "output_file" in locals() and os.path.exists(output_file):
            os.remove(output_file)