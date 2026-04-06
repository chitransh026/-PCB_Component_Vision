import gradio as gr
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image

# Load your trained model
model = YOLO('best.pt')  # Your model file must be in the same directory
CLASS_NAMES = model.names

def detect_components(image, conf_threshold=0.4):
    """Detect electronic components in uploaded image"""
    
    # Convert PIL to numpy if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Run inference
    results = model.predict(image, conf=conf_threshold, verbose=False)
    
    # Get annotated image
    annotated = results[0].plot()
    annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    
    # Generate summary
    if results[0].boxes:
        boxes = results[0].boxes
        summary = f"✅ Found {len(boxes)} components:\n\n"
        
        # Group by class for cleaner display
        class_counts = {}
        for box in boxes:
            class_id = int(box.cls[0])
            class_name = CLASS_NAMES[class_id]
            confidence = float(box.conf[0])
            
            if class_name not in class_counts:
                class_counts[class_name] = {'count': 0, 'confidences': []}
            class_counts[class_name]['count'] += 1
            class_counts[class_name]['confidences'].append(confidence)
        
        for name, data in class_counts.items():
            avg_conf = sum(data['confidences']) / len(data['confidences'])
            summary += f"• **{name}**: {data['count']}x (avg {avg_conf:.0%})\n"
    else:
        summary = f"❌ No components detected at confidence {conf_threshold:.2f}"
    
    return annotated, summary

# Create the Gradio interface
with gr.Blocks(title="PCB Component Vision") as demo:
    gr.Markdown("""
    # 🔍 PCB Component Vision
    
    ### Detect 61 electronic components in circuit boards
    Upload an image to identify components like resistors, capacitors, ICs, and more.
    """)
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Upload Circuit Board Image")
            conf_slider = gr.Slider(
                minimum=0.1, maximum=0.9, value=0.4, step=0.05,
                label="Confidence Threshold",
                info="Lower = more detections, Higher = more confident"
            )
            detect_btn = gr.Button("🔍 Detect Components", variant="primary")
        
        with gr.Column():
            output_image = gr.Image(label="Detection Results")
            output_text = gr.Textbox(label="Detection Summary", lines=12)
    
    detect_btn.click(
        fn=detect_components,
        inputs=[input_image, conf_slider],
        outputs=[output_image, output_text]
    )

if __name__ == "__main__":
    demo.launch()
