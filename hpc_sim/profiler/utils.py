import time
import torch
import torchvision.models as models
import psutil
import os
import openvino as ov
import numpy as np


def run_benchmark_logic(model_name="resnet50", use_openvino=False):
    """
    Loads a model, runs inference, and measures system performance.
    """
    print(f"--- Starting Benchmark: {model_name} (Optimized: {use_openvino}) ---")

    # 1. Prepare Data
    input_data = torch.randn(1, 3, 224, 224)

    # 2. Load Model
    if not use_openvino:
        # Standard PyTorch (Slow)
        weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=weights)
        model.eval()
    else:
        # OpenVINO Optimization (Fast)
        # First, load the pytorch model to convert it
        weights = models.ResNet50_Weights.DEFAULT
        pt_model = models.resnet50(weights=weights)
        pt_model.eval()

        # Convert to OpenVINO
        core = ov.Core()
        ov_model = ov.convert_model(pt_model, example_input=input_data)
        compiled_model = core.compile_model(ov_model, "CPU")
        model = compiled_model  # Replace the model object

    # 3. Measure Performance
    process = psutil.Process(os.getpid())
    process.cpu_percent(interval=None)  # This resets the CPU counter
    start_time = time.time()

    # Warmup
    if use_openvino:
        infer_request = model.create_infer_request()
        input_tensor = ov.Tensor(input_data.numpy())

    # Run 5 times
    with torch.no_grad():
        for _ in range(5):
            if use_openvino:
                infer_request.infer({0: input_tensor})
            else:
                _ = model(input_data)

    end_time = time.time()
    end_cpu = process.cpu_percent(interval=None)

    # 4. Calculate Results
    duration_seconds = end_time - start_time
    avg_inference_ms = (duration_seconds / 5) * 1000
    ram_usage_mb = process.memory_info().rss / (1024 * 1024)

    results = {
        "model_name": model_name,
        "inference_time_ms": round(avg_inference_ms, 2),
        "cpu_usage_percent": round(end_cpu, 2),
        "ram_usage_mb": round(ram_usage_mb, 2),
        "is_optimized": use_openvino
    }

    return results