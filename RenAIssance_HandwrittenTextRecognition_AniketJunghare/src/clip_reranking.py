import ast
import os
import numpy as np


def fuse_and_rerank(pred_texts, logprobs, clip_probs, alpha=0.5):
    """Combine normalized TrOCR log-probabilities with CLIP probabilities and rerank."""
    if not (len(pred_texts) == len(logprobs) == len(clip_probs)):
        raise ValueError(
            "pred_texts, logprobs, and clip_probs must have the same length"
        )
    if not pred_texts:
        return []

    logprobs_np = np.asarray(logprobs, dtype=float)
    clip_probs_np = np.asarray(clip_probs, dtype=float)
    norm_logprobs = (logprobs_np - logprobs_np.min()) / (
        logprobs_np.max() - logprobs_np.min() + 1e-8
    )
    final_scores = alpha * clip_probs_np + (1 - alpha) * norm_logprobs

    return sorted(
        zip(pred_texts, logprobs, clip_probs, final_scores.tolist()),
        key=lambda x: x[3],
        reverse=True,
    )


def main():
    import pandas as pd
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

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
    for _, row in df.iterrows():
        image_path = os.path.join(image_folder, row["image_name"])
        pred_texts = row["predictions"]
        logprobs = row["logprobs"]

        if not pred_texts:
            print(f"Skipping {row['image_name']}: no predictions")
            continue

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image: {image_path} — {e}")
            continue

        # CLIP Inference
        inputs = clip_processor(
            text=pred_texts, images=image, return_tensors="pt", padding=True
        ).to(device)
        with torch.no_grad():
            outputs = clip_model(**inputs)
            clip_probs = outputs.logits_per_image.softmax(dim=1)[0].cpu().tolist()

        reranked = fuse_and_rerank(pred_texts, logprobs, clip_probs, alpha=alpha)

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

