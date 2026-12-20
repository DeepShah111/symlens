"""HuggingFace Spaces entry point. Put runs/<config>/{config.json, f*_s*.pt, f*_s*.json} in the Space repo."""
import os
from app.gradio_app import build
build(os.environ.get("RUNS", "runs"), os.environ.get("CONFIG", "resnet18_phys_full"), "demo_samples").launch()
