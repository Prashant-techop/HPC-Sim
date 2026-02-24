# HPC-Sim: AI Inference Profiler 🚀

A proof-of-concept telemetry dashboard built to explore hardware-aware AI inference and deployment optimization. 

While most of my AI/ML coursework focuses on *training* models, I built this project to understand the systems engineering side—specifically, what happens when we deploy heavy models on resource-constrained hardware. This tool benchmarks standard Deep Learning execution against hardware-compiled execution, measuring the real-world trade-off between latency and CPU saturation.

## 🛠️ Tech Stack
* **Backend:** Python, Django
* **AI Engine:** PyTorch (Torchvision), Intel OpenVINO
* **System Telemetry:** `psutil`
* **Frontend:** HTML/CSS, Vanilla JS (Fetch API), Chart.js

## 🧠 How It Works
The application loads a heavy Convolutional Neural Network (ResNet50) and passes a dummy tensor through it to simulate a computer vision workload. 

Users can run the benchmark in two modes:
1. **Standard Mode (PyTorch):** Loads the model directly into CPU memory.
2. **Optimized Mode (OpenVINO):** Compiles the PyTorch model into an Intermediate Representation (IR) specifically tailored for the host CPU's instruction set.

The backend probes the OS kernel during execution to capture absolute inference latency (ms) and peak CPU thread utilization (%).

## 📊 Key Engineering Takeaway
During local testing, the dashboard revealed a critical deployment insight:
* **PyTorch** achieved ~50ms latency but brute-forced the hardware, spiking CPU usage to over 1100% (saturating ~12 logical cores).
* **OpenVINO** achieved ~54ms latency but optimized the workload to consume only ~520% CPU (~5 cores).

**Conclusion:** For edge deployment (e.g., drones, IoT), OpenVINO compilation extends battery life and reduces thermal throttling by cutting compute consumption in half, at the cost of only 4 milliseconds of speed. 

## 🐛 Known Issues & Future Scope
* **First-Run CPU Bug:** The `psutil` process tracker occasionally logs 0% CPU on the very first benchmark run due to how interval timing initializes. Running it a second time provides accurate metrics.
* **Future Features:** I plan to expand the telemetry to include GPU monitoring and RAM allocation graphs. 

---
*Built as a core engineering project to explore High-Performance Computing (HPC) AI concepts.*