"""
Facial Emotion Recognition (FER) - Single Image Inference & Prediction
"""
import argparse
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from models import EmotionHybridLSTMModel, EmotionCNNBaselineModel
from datasets import FER2013_EMOTIONS


def predict_emotion(image_path: str, checkpoint_path: str, model_type: str = "hybrid_lstm"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Image Preprocessing
    transform = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    raw_img = Image.open(image_path).convert("RGB")
    tensor_img = transform(raw_img).unsqueeze(0)  # Shape (1, 3, 112, 112)
    
    # 2. Model Loading
    if model_type == "hybrid_lstm":
        model = EmotionHybridLSTMModel(num_classes=7, hidden_dim=256, pretrained=False)
        tensor_img = tensor_img.unsqueeze(1)  # Shape (1, 1, 3, 112, 112)
    else:
        model = EmotionCNNBaselineModel(num_classes=7, pretrained=False)
        
    model.load_state_dict(torch.load(checkpoint_path, map_location=device), strict=False)
    model = model.to(device)
    model.eval()

    # 3. Inference
    with torch.no_grad():
        logits = model(tensor_img.to(device))
        probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()
        pred_class = int(torch.argmax(logits, dim=1).item())

    pred_emotion = FER2013_EMOTIONS[pred_class]
    confidence = probs[pred_class] * 100

    print("=" * 45)
    print(f"🎯 PREDICTED EMOTION: {pred_emotion.upper()} ({confidence:.2f}%)")
    print("=" * 45)
    print("Probability Distribution:")
    for idx, emo in FER2013_EMOTIONS.items():
        bar = "█" * int(probs[idx] * 30)
        print(f"  • {emo:<10}: {probs[idx]*100:5.2f}% | {bar}")

    return pred_emotion, confidence, probs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to input face image")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_hybrid_model_fer2013.pth", help="Path to .pth checkpoint")
    parser.add_argument("--model", type=str, default="hybrid_lstm", choices=["hybrid_lstm", "cnn_baseline"])
    args = parser.parse_args()
    
    predict_emotion(args.image, args.checkpoint, args.model)
