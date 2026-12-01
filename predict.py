import argparse
from pathlib import Path

from PIL import Image
import torch

from data import prepared_input
from model import display_density, get_device, load_model, log_density, native_map
from transalnet import BEST_CHECKPOINT


@torch.inference_mode()
def predict_one(model, path, size, device):
    image, original = prepared_input(path, size)
    logits = log_density(model, image.unsqueeze(0).to(device))
    density = display_density(logits)[0, 0].cpu().numpy()
    return native_map(density, original)


def main():
    parser = argparse.ArgumentParser(description="Predict a saliency map for a single image.")
    parser.add_argument("--checkpoint", type=Path, default=BEST_CHECKPOINT)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("prediction.png"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".png":
        parser.error("--out must be a PNG path to preserve the 16-bit grayscale map.")
    if args.image.resolve() == args.out.resolve():
        parser.error("Choose a separate output path for the prediction.")
    device = get_device(args.device)
    model, state = load_model(args.checkpoint, device)
    prediction = predict_one(model, args.image, state["size"], device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(prediction).save(args.out)
    print(f"{args.out} | {prediction.shape[1]} x {prediction.shape[0]} | 16-bit grayscale")


if __name__ == "__main__":
    main()
