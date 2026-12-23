from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")

def generate_text(text):

    result = generator(
        text,
        max_new_tokens=30,
        num_return_sequences=1,
        truncation=True,
        pad_token_id=generator.tokenizer.eos_token_id
    )

    return result[0]["generated_text"]