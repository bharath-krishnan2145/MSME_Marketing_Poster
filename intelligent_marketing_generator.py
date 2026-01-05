import torch
from transformers import pipeline, CLIPProcessor, CLIPModel
from diffusers import DiffusionPipeline
from PIL import Image, ImageDraw, ImageFont
import os

# --- Configuration ---
MODEL_CONFIG = {
    "text_generation": "distilgpt2",
    "image_generation": "stabilityai/stable-diffusion-2-1-base",
    "alignment": "openai/clip-vit-base-patch32",
    "translation": "facebook/nllb-200-distilled-600M"
}

# --- Dictionary of supported Indian Languages ---
SUPPORTED_LANGUAGES = {
    "1": {"name": "English", "code": "eng_Latn"},
    "2": {"name": "Hindi (हिन्दी)", "code": "hin_Deva"},
    "3": {"name": "Tamil (தமிழ்)", "code": "tam_Taml"},
    "4": {"name": "Telugu (తెలుగు)", "code": "tel_Telu"},
    "5": {"name": "Kannada (ಕನ್ನಡ)", "code": "kan_Knda"},
    "6": {"name": "Malayalam (മലയാളം)", "code": "mal_Mlym"},
    "7": {"name": "Bengali (বাংলা)", "code": "ben_Beng"},
    "8": {"name": "Marathi (मराठी)", "code": "mar_Deva"},
    "9": {"name": "Gujarati (ગુજરાતી)", "code": "guj_Gujr"},
}


# --- Module 1: Content Generation ---
def generate_marketing_text(product_description: str) -> dict:
    """Generates a tagline and a short social media post for a product."""
    print("Step 1: Generating marketing text...")
    text_generator = pipeline("text-generation", model=MODEL_CONFIG["text_generation"])
    
    prompt_tagline = f"A catchy, short tagline for a product described as: '{product_description}'. Tagline:"
    prompt_body = f"A creative social media post for a product that is '{product_description}'. The post:"

    tagline_result = text_generator(prompt_tagline, max_new_tokens=15, num_return_sequences=1)
    body_result = text_generator(prompt_body, max_new_tokens=50, num_return_sequences=1)
    
    tagline = tagline_result[0]['generated_text'].replace(prompt_tagline, "").strip()
    body = body_result[0]['generated_text'].replace(prompt_body, "").strip()

    print(f"-> Generated Tagline: {tagline}")
    print(f"-> Generated Body Text: {body}")
    
    return {"tagline": tagline, "body": body}


# --- Module 2: Visual Asset Generation ---
def generate_visual_asset(text_prompt: str) -> Image.Image:
    """Generates an image based on a text prompt using a diffusion model."""
    print("\nStep 2: Generating visual asset...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    pipe = DiffusionPipeline.from_pretrained(
        MODEL_CONFIG["image_generation"],
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )
    pipe = pipe.to(device)

    image = pipe(prompt=text_prompt, num_inference_steps=30).images[0]
    print("-> Image generated successfully.")
    return image


# --- Module 3: Cross-Modal Alignment ---
def check_text_image_alignment(image: Image.Image, texts: list) -> dict:
    """Calculates the alignment score between an image and a list of texts using CLIP."""
    print("\nStep 3: Checking text-image alignment...")
    model = CLIPModel.from_pretrained(MODEL_CONFIG["alignment"])
    processor = CLIPProcessor.from_pretrained(MODEL_CONFIG["alignment"])
    
    inputs = processor(text=texts, images=image, return_tensors="pt", padding=True)
    
    outputs = model(**inputs)
    logits_per_image = outputs.logits_per_image
    probs = logits_per_image.softmax(dim=1)
    
    scores = {text: f"{prob.item()*100:.2f}%" for text, prob in zip(texts, probs[0])}
    print(f"-> Alignment Scores: {scores}")
    return scores


# --- Module 4: Multilingual Translation ---
def translate_text(text: str, target_language_code: str, lang_name: str) -> str:
    """Translates text to a target language using the NLLB model."""
    print(f"\nStep 4: Translating text to {lang_name}...")
    translator = pipeline('translation', model=MODEL_CONFIG["translation"], src_lang='eng_Latn', tgt_lang=target_language_code)
    
    translated_output = translator(text, max_length=100)
    translated_text = translated_output[0]['translation_text']
    
    print(f"-> Original: '{text}'")
    print(f"-> Translated: '{translated_text}'")
    return translated_text


# --- Module 5: Layout Optimization (Heuristic Approach) ---
def create_final_layout(base_image: Image.Image, text_elements: dict, output_path: str = "marketing_poster.png"):
    """Creates a simple poster by overlaying text on the generated image."""
    print("\nStep 5: Creating final layout...")
    
    W, H = base_image.size
    BANNER_HEIGHT = 150
    final_poster = Image.new("RGB", (W, H + BANNER_HEIGHT), "white")
    final_poster.paste(base_image, (0, 0))
    
    draw = ImageDraw.Draw(final_poster)
    
    # IMPORTANT NOTE: For Indian languages to display correctly, you need a font that supports them.
    # 'Nirmala.ttf' is a good font available on Windows.
    # If on another OS, you may need to download a font like Google's 'NotoSans' and provide its path.
    font_path = "Nirmala.ttf" # <-- You might need to change this path
    try:
        tagline_font = ImageFont.truetype(font_path, 32)
        body_font = ImageFont.truetype(font_path, 18)
    except IOError:
        print(f"Font '{font_path}' not found. Using default font. Indian languages may not display correctly.")
        tagline_font = ImageFont.load_default()
        body_font = ImageFont.load_default()
        
    tagline = text_elements['tagline']
    draw.text((20, H + 20), tagline, fill="black", font=tagline_font)
    
    body_text = text_elements['body']
    draw.text((20, H + 70), body_text, fill="gray", font=body_font)
    
    final_poster.save(output_path)
    print(f"-> Final marketing poster saved to '{output_path}'")
    return final_poster


# --- Main Orchestration Logic ---
if __name__ == "__main__":
    print("--- Welcome to the AI Marketing Generator for MSMEs ---")

    # --- Step A: User provides the product description ---
    product_info = input("STEP A: Please describe the product you want to promote (e.g., 'fresh organic mango juice'):\n> ")
    
    # --- Step B: User selects the language ---
    print("\nSTEP B: Please select a target language for the tagline:")
    for key, value in SUPPORTED_LANGUAGES.items():
        print(f"  {key}: {value['name']}")

    while True:
        choice = input("Enter the number for your choice: ")
        if choice in SUPPORTED_LANGUAGES:
            selected_language = SUPPORTED_LANGUAGES[choice]
            break
        else:
            print("Invalid choice. Please try again.")
    
    print(f"\nGreat! Generating a campaign for '{product_info}' with the tagline in {selected_language['name']}.\n")
    
    # 1. Generate marketing text in English first
    marketing_content = generate_marketing_text(product_info)
    
    # 2. Generate an image based on the English description
    visual_prompt = f"A high-quality commercial photograph of {product_info}, clean background, professional lighting."
    generated_image = generate_visual_asset(visual_prompt)

    # 3. Check alignment of the English text with the image
    check_text_image_alignment(
        image=generated_image, 
        texts=[marketing_content["tagline"], marketing_content["body"]]
    )

    # 4. Translate the tagline based on the user's choice
    final_tagline = ""
    if selected_language['code'] != "eng_Latn":
        final_tagline = translate_text(
            text=marketing_content["tagline"], 
            target_language_code=selected_language['code'],
            lang_name=selected_language['name']
        )
    else:
        # If English is chosen, just use the original tagline
        print("\nStep 4: English selected, no translation required.")
        final_tagline = marketing_content["tagline"]
    
    # 5. Create the poster with the final text
    poster_text = {
        "tagline": final_tagline,
        "body": marketing_content["body"] # The body remains in English
    }
    create_final_layout(generated_image, poster_text)

    print("\n--- Process Complete! ---")
    print(f"Your poster has been saved as 'marketing_poster.png' in the 'msme' folder.")