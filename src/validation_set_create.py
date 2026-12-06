from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

source_dir = Path("data/carpet/train/good")
val_dir = Path("data/carpet/val/good")

images = sorted(source_dir.glob("*.png"))

train_images, val_images = train_test_split(
    images,
    test_size=0.2,
    random_state=42
)

val_dir.mkdir(parents=True, exist_ok=True)

for image in val_images:
    shutil.copy2(image, val_dir / image.name)

print("Training images:", len(train_images))
print("Validation images:", len(val_images))