import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
)

# ======================================================
# Chargement des modèles
# ======================================================
print("Chargement des modèles...")

# BLIP
blip_name = "Salesforce/blip-image-captioning-base"
processor = BlipProcessor.from_pretrained(blip_name)
blip_model = BlipForConditionalGeneration.from_pretrained(blip_name)

# Traducteur
trans_model_name = "Helsinki-NLP/opus-mt-en-fr"
tokenizer = AutoTokenizer.from_pretrained(trans_model_name)
translator = AutoModelForSeq2SeqLM.from_pretrained(trans_model_name)
print("Modèles chargés !")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
blip_model.to(device)
translator.to(device)
current_image = None


# ======================================================
# Choisir une image
# ======================================================
def choisir_image():
    global current_image

    path = filedialog.askopenfilename(
        title="Choisir une image",
        filetypes=[
            ("Images", "*.jpg *.jpeg *.png *.bmp *.webp")
        ]
    )

    if not path:
        return

    current_image = path
    img = Image.open(path)
    img.thumbnail((400, 400))
    photo = ImageTk.PhotoImage(img)
    image_label.configure(image=photo)
    image_label.image = photo

    result_text.delete("1.0", tk.END)
    result_text.insert(tk.END, "Image sélectionnée.\nCliquez sur 'Générer la description'.")

# ======================================================
# Générer description
# ======================================================

def generer_description():

    if current_image is None:
        messagebox.showwarning(
            "Attention",
            "Veuillez choisir une image."
        )
        return

    image = Image.open(current_image).convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output = blip_model.generate(
            **inputs,
            max_new_tokens=30
        )

    caption_en = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    translated = tokenizer(
        [caption_en],
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    translated = {k: v.to(device) for k, v in translated.items()}

    with torch.no_grad():
        translated_ids = translator.generate(**translated)

    caption_fr = tokenizer.decode(
        translated_ids[0],
        skip_special_tokens=True
    )

    result_text.delete("1.0", tk.END)

    result_text.insert(
        tk.END,
        "Description detecté :\n\n"
    )

    result_text.insert(
        tk.END,
        caption_fr
    )


# ======================================================
# Interface
# ======================================================

root = tk.Tk()
root.title("Description automatique d'images")
root.geometry("700x700")
root.resizable(False, False)

title = tk.Label(
    root,
    text="Description automatique d'images avec BLIP",
    font=("Arial", 16, "bold")
)

title.pack(pady=10)

image_label = tk.Label(root)
image_label.pack(pady=10)

btn_open = tk.Button(
    root,
    text="Choisir une image",
    command=choisir_image,
    width=25,
    height=2
)

btn_open.pack(pady=5)

btn_generate = tk.Button(
    root,
    text="Générer la description",
    command=generer_description,
    width=25,
    height=2
)

btn_generate.pack(pady=5)

result_text = tk.Text(
    root,
    width=80,
    height=15,
    font=("Arial", 11)
)

result_text.pack(padx=10, pady=15)

root.mainloop()