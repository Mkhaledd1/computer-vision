"""Web demo: upload a tomato leaf photo, get a diagnosis.  python app.py
Ready for Hugging Face Spaces (Gradio SDK)."""
import cv2
import gradio as gr
import numpy as np

from predict import load_model, predict

backbone, head = load_model()


def diagnose(image):
    return predict(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR), backbone, head)


gr.Interface(fn=diagnose, inputs=gr.Image(type="numpy", label="Tomato leaf photo"),
             outputs=gr.Label(num_top_classes=3, label="Diagnosis"),
             title="Tomato Leaf Disease Classifier",
             description="ResNet18 transfer learning on PlantVillage (5 classes). Student project, not for real agronomy decisions.").launch()
