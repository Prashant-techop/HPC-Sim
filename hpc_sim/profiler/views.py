import json
from django.shortcuts import render
from django.http import JsonResponse
from .utils import run_benchmark_logic
from .models import BenchmarkRun


def dashboard(request):
    return render(request, 'profiler/dashboard.html')


def run_benchmark(request):
    if request.method == "POST":
        # Parse the JSON data from the frontend
        data = json.loads(request.body)
        mode = data.get('mode', 'standard')  # Default to standard

        use_openvino = (mode == 'optimized')

        # Run Logic
        results = run_benchmark_logic(model_name="resnet50", use_openvino=use_openvino)

        # Save to DB
        BenchmarkRun.objects.create(
            model_name=results['model_name'],
            is_optimized=results['is_optimized'],
            inference_time_ms=results['inference_time_ms'],
            cpu_usage_percent=results['cpu_usage_percent'],
            ram_usage_mb=results['ram_usage_mb']
        )

        return JsonResponse(results)

    return JsonResponse({"error": "Invalid request"}, status=400)