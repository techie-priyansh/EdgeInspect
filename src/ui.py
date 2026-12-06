# import gradio as gr
# import cv2
# import os
# from src.detector import DefectDetector

# # Path resolution
# ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# MODELS_DIR = os.path.join(ROOT_DIR, "models")

# # CSS to force square aspect ratio and remove black empty space
# custom_css = """
# #live-monitor {
#     aspect-ratio: 1 / 1 !important;
#     width: 100% !important;
#     height: auto !important;
# }
# #live-monitor .image-container, #live-monitor img {
#     height: 100% !important;
#     width: 100% !important;
#     object-fit: contain !important;
# }
# """

# detector = DefectDetector(MODELS_DIR)

# def process_video_stream(video_path, product_name):
#     if not video_path:
#         yield None, [], "Error: No input video. Please upload or select a sample."
#         return

#     cap = cv2.VideoCapture(video_path)
#     gallery = []
#     total, defects = 0, 0

#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
        
#         total += 1
#         status, annotated_frame, is_defect = detector.inspect(frame, product_name)
#         img_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        
#         if is_defect:
#             defects += 1
#             if len(gallery) < 15:
#                 gallery.append((img_rgb.copy(), status))
#             color = (255, 0, 0)
#         else:
#             color = (0, 255, 0)
            
#         cv2.putText(img_rgb, status, (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
        
#         yield_rate = ((total - defects) / total) * 100 if total > 0 else 0
#         report = (
#             f"FACTORY ANALYTICS REPORT\n"
#             f"Product: {product_name.upper()}\n"
#             f"Total Inspected: {total}\n"
#             f"Defects Blocked: {defects}\n"
#             f"Production Yield: {yield_rate:.2f}%"
#         )
        
#         yield img_rgb, gallery, report

#     cap.release()

# with gr.Blocks(theme=gr.themes.Soft(), css=custom_css) as demo:
#     gr.Markdown("# Industrial Quality Control System (Hybrid AI)")
    
#     with gr.Row(equal_height=False):
#         with gr.Column(scale=1):
#             product_type = gr.Dropdown(
#                 choices=["wood", "zipper", "pill"], 
#                 value="wood", 
#                 label="Product Line Selection"
#             )
#             input_vid = gr.Video(label="Conveyor Input", height=400)
#             btn = gr.Button("RUN ANALYSIS", variant="primary")
#             results = gr.Textbox(label="Operational Statistics", lines=6)
        
#         with gr.Column(scale=1):
#             output_live = gr.Image(
#                 label="Live AI Insight Monitor", 
#                 interactive=False, 
#                 elem_id="live-monitor"
#             )
            
#     gr.Markdown("### Captured Defects Gallery")
#     gallery = gr.Gallery(label="Detection History", columns=5, height="auto")
    
#     # Disable auto-API generation for the button to prevent Gradio schema parsing crash
#     btn.click(
#         fn=process_video_stream, 
#         inputs=[input_vid, product_type], 
#         outputs=[output_live, gallery, results],
#         api_name=False
#     )

#     # Display sample videos dynamically from the data/samples folder
#     example_folder = os.path.join(ROOT_DIR, "data", "samples")
#     if os.path.exists(example_folder):
#         vid_files = [[os.path.join(example_folder, f)] for f in os.listdir(example_folder) if f.endswith('.mp4')]
#         if vid_files:
#             gr.Examples(
#                 examples=vid_files, 
#                 inputs=input_vid,
#                 label="Or click on an available sample video below to run the demo:",
#                 api_name=False
#             )



import gradio as gr
import torch
import numpy as np
import cv2

from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
from src.model_loader import load_patchcore

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.9934

# Load model once
model = load_patchcore()
model.to(DEVICE)
model.eval()


def inspect_image(image):
    if image is None:
        return None, None, "Please upload an image."

    image = image.convert("RGB")

    tensor = (
        pil_to_tensor(image)
        .float()
        .div(255.0)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.inference_mode():
        output = model(tensor)

    score = output.pred_score.item()
    prediction = "DEFECT" if score > THRESHOLD else "NORMAL"

    anomaly_map = output.anomaly_map[0, 0].cpu().numpy()

    # Normalize heatmap for visualization
    heatmap = cv2.normalize(
        anomaly_map, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    heatmap = cv2.resize(
        heatmap,
        image.size,
        interpolation=cv2.INTER_LINEAR
    )

    original = np.array(image)
    overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

    report = (
        f"Inspection Result: {prediction}\n"
        f"Anomaly Score: {score:.4f}\n"
        f"Decision Threshold: {THRESHOLD:.4f}\n"
        f"Device: {DEVICE}"
    )

    return image, overlay, report


with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown("# EdgeInspect — Industrial Visual Inspection")
    gr.Markdown("PatchCore-based anomaly detection | MVTec AD — Carpet")

    with gr.Row():
        input_image = gr.Image(
            type="pil",
            label="Upload Product Image"
        )

        original_output = gr.Image(
            label="Original Image"
        )

        heatmap_output = gr.Image(
            label="Anomaly Heatmap Overlay"
        )

    inspect_button = gr.Button(
        "RUN INSPECTION",
        variant="primary"
    )

    report_output = gr.Textbox(
        label="Inspection Report",
        lines=5
    )

    inspect_button.click(
        fn=inspect_image,
        inputs=input_image,
        outputs=[
            original_output,
            heatmap_output,
            report_output
        ],
        api_name=False
    )


if __name__ == "__main__":
    demo.launch()
