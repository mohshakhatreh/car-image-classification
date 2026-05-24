"""
inference.py — CLI inference script
Usage:
    python src/inference.py --image car.jpg --checkpoint /content/checkpoints/resnet50_best.pth --top_k 5
"""

import argparse
import torch
import scipy.io
from PIL import Image
from torchvision import transforms
from model import CarClassifier

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def load_class_names(meta_path: str):
    meta = scipy.io.loadmat(meta_path)["class_names"][0]
    return [str(meta[i][0]) for i in range(len(meta))]


def predict_car(image_input, model, class_names, device, top_k=5):
    """
    Accept a file path, PIL Image, or tensor.
    Returns list of (class_name, confidence) tuples.
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        img = image_input

    if not isinstance(img, torch.Tensor):
        img = TRANSFORM(img)

    img = img.unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(img)
        probs = torch.softmax(logits, dim=1)
        top_probs, top_idxs = probs.topk(top_k, dim=1)

    results = []
    for prob, idx in zip(top_probs[0].cpu().tolist(), top_idxs[0].cpu().tolist()):
        results.append((class_names[idx], prob))
    return results


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = load_class_names(args.meta_path)

    model = CarClassifier(num_classes=196).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded checkpoint (epoch {ckpt['epoch']}, val_acc={ckpt['val_acc']:.4f})\n")

    results = predict_car(args.image, model, class_names, device, top_k=args.top_k)

    print(f"Top-{args.top_k} predictions for: {args.image}")
    print("─" * 50)
    for rank, (name, conf) in enumerate(results, 1):
        bar = "█" * int(conf * 30)
        print(f"  {rank}. {name:<45} {conf*100:5.1f}%  {bar}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",      required=True,  help="Path to car image")
    parser.add_argument("--checkpoint", required=True,  help="Path to .pth checkpoint")
    parser.add_argument("--meta_path",  default="/content/stanford_cars/car_devkit/devkit/cars_meta.mat")
    parser.add_argument("--top_k",      type=int, default=5)
    main(parser.parse_args())
