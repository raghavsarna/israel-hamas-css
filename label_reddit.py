import pandas as pd
import time
from tqdm import tqdm
import google.generativeai as genai

API_KEY = "YOUR_API_KEY_HERE"  # <-- use your key
genai.configure(api_key=API_KEY)

MODEL_NAME = "gemini-2.5-flash"
BATCH_SIZE = 10
SAVE_EVERY = 100
TEXT_COL = "clean_text_comments"
OUTPUT_PATH = "Dataset/reddit_labeled_fast.xlsx"

df = pd.read_excel("Dataset/reddit.xlsx")

# Make sure Label column exists and is string type
if "Label" not in df.columns:
    df["Label"] = ""
else:
    df["Label"] = df["Label"].astype(str)

def label_batch(texts):
    """Label a batch of texts (list of strings)."""
    joined = "\n\n".join(
        [f"Text {i+1}: {t}" for i, t in enumerate(texts)]
    )
    prompt = f"""
You are labeling Reddit comments about the Israel–Hamas conflict.

Assign one label per text using these categories:
- Pro-Palestine
- Pro-Israel
- Neutral/Mixed
- Unclear/Other

Return output in the format:
Text 1: <label>
Text 2: <label>
...

Here are the texts:
{joined}
    """

    try:
        model = genai.GenerativeModel(MODEL_NAME)
        response = model.generate_content(prompt)
        lines = response.text.strip().split("\n")
        labels = []
        for i in range(len(texts)):
            label_line = [l for l in lines if l.lower().startswith(f"text {i+1}".lower())]
            if label_line:
                lbl = label_line[0].split(":")[-1].strip()
                labels.append(lbl)
            else:
                labels.append("Unclear/Other")
        return labels
    except Exception as e:
        print("Error in batch:", e)
        return ["Unclear/Other"] * len(texts)

# Process in batches
for start in tqdm(range(0, len(df), BATCH_SIZE)):
    end = min(start + BATCH_SIZE, len(df))
    sub_df = df.iloc[start:end]

    unlabeled_idx = sub_df[df["Label"].eq("")].index.tolist()
    if unlabeled_idx:
        texts = df.loc[unlabeled_idx, TEXT_COL].astype(str).tolist()
        labels = label_batch(texts)
        for i, idx in enumerate(unlabeled_idx):
            df.at[idx, "Label"] = labels[i]
        time.sleep(0.5)  # small pause between batches

    if start % SAVE_EVERY == 0:
        df.to_excel(OUTPUT_PATH, index=False)

df.to_excel(OUTPUT_PATH, index=False)
print("✅ Done! Saved to:", OUTPUT_PATH)
