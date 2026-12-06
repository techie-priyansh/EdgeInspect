
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from model_loader import load_patchcore


def run_validation_inference(model, image_dir, device):
    image_paths = sorted(Path(image_dir).glob("*.png"))

    scores = []
    anomaly_maps = []

    model.eval()
    model.to(device)

    with torch.inference_mode():
        for image_path in image_paths:
            image = Image.open(image_path).convert("RGB")

            image_tensor = pil_to_tensor(image).float() / 255.0
            image_tensor = image_tensor.unsqueeze(0).to(device)

            output = model(image_tensor)

            scores.append(output.pred_score.cpu())
            anomaly_maps.append(output.anomaly_map.cpu())

    scores = torch.cat(scores)
    anomaly_maps = torch.cat(anomaly_maps)

    print("Images processed:", len(image_paths))
    print("Scores shape:", scores.shape)
    print("Anomaly maps shape:", anomaly_maps.shape)

    return scores, anomaly_maps


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_patchcore()
    
    scores, anomaly_maps = run_validation_inference(
        model=model,
        image_dir="data/carpet/val/good",
        device=device,
    )

    print("\n--- Validation Statistics ---")
    print("Score minimum:", scores.min().item())
    print("Score maximum:", scores.max().item())
    print("Score mean:", scores.mean().item())
    print("Score 99th percentile:", torch.quantile(scores, 0.99).item())

    print("Anomaly map minimum:", anomaly_maps.min().item())
    print("Anomaly map maximum:", anomaly_maps.max().item())
    
    output_dir = Path("outputs/validation")
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(scores, output_dir / "validation_scores.pt")
    torch.save(anomaly_maps, output_dir / "validation_anomaly_maps.pt")

    print("\nInference outputs saved successfully.")
    
    # # Calibrate image-level postprocessor
    # image_min = scores.min()
    # image_max = scores.max()
    # image_threshold = torch.quantile(scores, 0.99)

    # model.post_processor.image_min_max_metric.min = image_min
    # model.post_processor.image_min_max_metric.max = image_max
    # model.post_processor.image_threshold = image_threshold

    # print("\n--- Image Postprocessor Calibration ---")
    # print("Image minimum:", model.post_processor.image_min_max_metric.min)
    # print("Image maximum:", model.post_processor.image_min_max_metric.max)
    # print("Image threshold:", model.post_processor.image_threshold)
    
    
    # --- Postprocessor Calibration ---

    calibration_values = {
        "_image_threshold": torch.quantile(scores, 0.99),
        "_pixel_threshold": model.post_processor.pixel_threshold.cpu(),
        "image_min": scores.min(),
        "image_max": scores.max(),
        "pixel_min": anomaly_maps.min(),
        "pixel_max": anomaly_maps.max(),
    }

    model.post_processor.load_state_dict(
        calibration_values,
        strict=True
    )

    print("\n--- Calibrated Postprocessor ---")
    for key, value in model.post_processor.state_dict().items():
        print(key, value)

    torch.save(
        model.state_dict(),
        "models/patchcore_carpet_export/patchcore_carpet_calibrated.pth",
    )

    print("\nCalibrated checkpoint saved.")
