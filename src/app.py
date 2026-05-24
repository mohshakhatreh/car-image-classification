"""
app.py — Gradio web demo
Usage:
    python src/app.py --checkpoint /content/checkpoints/resnet50_best.pth
    python src/app.py --checkpoint /content/checkpoints/resnet50_best.pth --share
"""

import argparse
import numpy as np
import torch
import scipy.io
import gradio as gr
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from model import CarClassifier
from inference import predict_car, TRANSFORM

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def load_model_and_classes(checkpoint_path, meta_path, device):
    meta = scipy.io.loadmat(meta_path)["class_names"][0]
    class_names = [str(meta[i][0]) for i in range(len(meta))]

    model = CarClassifier(num_classes=196).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, class_names


def predict_with_gradcam(pil_image, model, class_names, device, top_k=5):
    tensor = TRANSFORM(pil_image.convert("RGB")).unsqueeze(0).to(device)

    # Top-K predictions
    results = predict_car(pil_image, model, class_names, device, top_k)

    # Grad-CAM on top prediction
    target_layers = [model.backbone.layer4[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)
    top_class = results[0][0]
    top_idx = class_names.index(top_class)
    grayscale_cam = cam(input_tensor=tensor,
                        targets=[ClassifierOutputTarget(top_idx)])[0]

    # Overlay heatmap
    rgb_img = np.array(pil_image.convert("RGB").resize((224, 224))) / 255.0
    cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

    label_str = "\n".join(
        [f"{'█'*int(c*20):<20}  {n}  ({c*100:.1f}%)" for n, c in results]
    )
    return cam_image, label_str


def build_app(checkpoint_path, meta_path, share=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_model_and_classes(checkpoint_path, meta_path, device)

    def _predict(image):
        pil = Image.fromarray(image)
        cam_img, labels = predict_with_gradcam(pil, model, class_names, device)
        return cam_img, labels

    demo = gr.Interface(
        fn=_predict,
        inputs=gr.Image(label="Upload a car image"),
        outputs=[
            gr.Image(label="Grad-CAM Heatmap"),
            gr.Textbox(label="Top-5 Predictions", lines=6),
        ],
        title="🚗 Car Image Classifier — Stanford Cars (196 classes)",
        description=(
            "Upload a photo of a car. The model will predict its make, model, and year. "
            "The heatmap shows which regions drove the prediction."
        ),
        examples=[],
        theme=gr.themes.Soft(),
    )
    demo.launch(share=share)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--meta_path",  default="/content/stanford_cars/car_devkit/devkit/cars_meta.mat")
    parser.add_argument("--share",      action="store_true")
    args = parser.parse_args()
    build_app(args.checkpoint, args.meta_path, args.share)
