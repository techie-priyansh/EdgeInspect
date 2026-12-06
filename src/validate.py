
from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from model_loader import load_patchcore

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("CUDA available: ", torch.cuda.is_available())
THRESHOLD = 0.9934

def predict(model, image_path):
    image = Image.open(image_path).convert("RGB")
    tensor = pil_to_tensor(image).float().div(255).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        output = model(tensor)

    return output.pred_score.item(), output.anomaly_map.cpu()


if __name__ == "__main__":
    model = load_patchcore()
    model.to(DEVICE)
    model.eval()

    test_dir = Path("data/carpet/test")

    for category in ["good", "cut", "hole", "color"]:
        image_paths = sorted((test_dir / category).glob("*.png"))

        if not image_paths:
            continue

        scores = []

        for image_path in image_paths[:15]:
            score, anomaly_map = predict(model, image_path)
            scores.append(score)

            prediction = "DEFECT" if score > THRESHOLD else "NORMAL"

            print(
                f"{category}/{image_path.name}: "
                f"Score={score:.4f}, Prediction={prediction}"
            )

        print(f"\n{category}: Mean score = {sum(scores)/len(scores):.4f}\n")
