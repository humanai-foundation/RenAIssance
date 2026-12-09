import torch
import pandas as pd
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import ast

# ==== Helpers ====
_MAX_VALID_CONTEXT_LENGTH = 100_000


def _is_valid_context_length(value):
    return isinstance(value, int) and not isinstance(value, bool) and 0 < value <= _MAX_VALID_CONTEXT_LENGTH


def get_clip_max_length(clip_model, clip_processor=None):
    """Return a validated maximum context length for the CLIP text encoder."""
    text_config = getattr(getattr(clip_model, "config", None), "text_config", None)
    max_length = getattr(text_config, "max_position_embeddings", None)
    if _is_valid_context_length(max_length):
        return max_length
    tokenizer = getattr(clip_processor, "tokenizer", None)
    tokenizer_max = getattr(tokenizer, "model_max_length", None)
    if _is_valid_context_length(tokenizer_max):
        return tokenizer_max
    return None


def rerank_candidates(image, pred_texts, logprobs, clip_model, clip_processor, alpha=0.5, device=None):
    """Score OCR candidates with CLIP, fuse with TrOCR logprobs, and return ranked tuples."""
    original_texts = list(pred_texts)
    max_length = get_clip_max_length(clip_model, clip_processor)
    processor_kwargs = {
        "text": list(original_texts),
        "images": image,
        "return_tensors": "pt",
        "padding": True,
        "truncation": True,
    }
    if max_length is not None:
        processor_kwargs["max_length"] = max_length

    # CLIP Inference
    inputs = clip_processor(**processor_kwargs)
    if device is not None:
        inputs = inputs.to(device)
    with torch.no_grad():
        outputs = clip_model(**inputs)
        clip_probs = outputs.logits_per_image.softmax(dim=1)[0].cpu().tolist()

    # Normalize logprobs
    logprobs_np = np.array(logprobs)
    norm_logprobs = (logprobs_np - logprobs_np.min()) / (logprobs_np.max() - logprobs_np.min() + 1e-8)
    final_scores = alpha * np.array(clip_probs) + (1 - alpha) * norm_logprobs

    # Rerank predictions while preserving complete original candidate strings
    return sorted(
        zip(original_texts, logprobs, clip_probs, final_scores),
        key=lambda x: x[3],
        reverse=True,
    )


def main():
    # ==== Configuration ====
    csv_path = "output/mim_trocr_predictions.csv"
    image_folder = "Working_dataset/test"
    clip_model_name = "openai/clip-vit-base-patch32"
    alpha = 0.5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==== Load Data ====
    df = pd.read_csv(csv_path)
    df["predictions"] = df["predictions"].apply(ast.literal_eval)
    df["logprobs"] = df["logprobs"].apply(ast.literal_eval)

    # ==== Load CLIP ====
    clip_model = CLIPModel.from_pretrained(clip_model_name).to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained(clip_model_name)

    # ==== Process Each Image ====
    for idx, row in df.iterrows():
        image_path = f"{image_folder}/{row['image_name']}"
        pred_texts = row["predictions"]
        logprobs = row["logprobs"]

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image: {image_path} — {e}")
            continue

        reranked = rerank_candidates(
            image=image,
            pred_texts=pred_texts,
            logprobs=logprobs,
            clip_model=clip_model,
            clip_processor=clip_processor,
            alpha=alpha,
            device=device,
        )

        # ==== Output ====
        print("-------------------------------------------------------------------------------------------")
        print(f"\n Image: {row['image_name']}")
        print(f" Ground Truth         : {row['ground_truth']}\n")

        # Top prediction
        top_pred, top_lp, top_cp, top_score = reranked[0]
        print(f" Top Prediction       : {top_pred}")
        print(f"    LogProb           : {top_lp:.2f}")
        print(f"    CLIP Score        : {top_cp:.4f}")
        print(f"    Combined Score    : {top_score:.4f}")

        # Show all predictions
        print("\n All Predictions:")
        for i, (pred, lp, cp, score) in enumerate(reranked):
            print(f"{i+1}. {pred}")
            print(f"    LogProb: {lp:.2f},  CLIP: {cp:.4f},  Score: {score:.4f}")
        print("-------------------------------------------------------------------------------------------")


if __name__ == "__main__":
    main()

