
import torch
from anomalib.models import Patchcore


def load_patchcore(checkpoint_path="models/patchcore_carpet_export/patchcore_carpet_calibrated.pth"):
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        pre_trained=False,
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
        precision="float32",
    )

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print("PatchCore model loaded successfully.")
    print("Memory bank shape:", model.model.memory_bank.shape)

    return model


if __name__ == "__main__":
    model = load_patchcore()
