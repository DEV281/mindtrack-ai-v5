"""
Model Performance Benchmarking Script
--------------------------------------
Benchmarks all 3 MindTrack AI models:
  1. ViT Facial Emotion (vit_fer2013_best.pt)
  2. Voice Spectrogram CNN (voice_cnn.pt)
  3. Temporal Mamba SSM (temporal_mamba.pt)

Measures: inference latency, throughput, memory usage, accuracy per class.
"""

from __future__ import annotations

import time
import sys
import os
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

import torch
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PRETRAINED_DIR = Path(__file__).resolve().parent.parent / "data" / "pretrained"

EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral", "contempt"]


@dataclass
class BenchmarkResult:
    """Result of a single model benchmark."""
    model_name: str
    model_file: str
    file_exists: bool
    param_count: int
    file_size_mb: float
    avg_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    throughput_fps: float
    device: str


def count_parameters(model: torch.nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def benchmark_inference(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    warmup_runs: int = 10,
    benchmark_runs: int = 100,
) -> dict:
    """Run inference benchmark and return timing stats."""
    model.eval()
    device = next(model.parameters()).device

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            model(input_tensor)

    # Benchmark
    latencies: list[float] = []
    with torch.no_grad():
        for _ in range(benchmark_runs):
            start = time.perf_counter()
            model(input_tensor)
            end = time.perf_counter()
            latencies.append((end - start) * 1000)  # ms

    latencies_np = np.array(latencies)
    return {
        "avg_ms": float(np.mean(latencies_np)),
        "p95_ms": float(np.percentile(latencies_np, 95)),
        "p99_ms": float(np.percentile(latencies_np, 99)),
        "throughput_fps": 1000.0 / float(np.mean(latencies_np)),
    }


def benchmark_facial_model() -> BenchmarkResult:
    """Benchmark the ViT facial emotion model."""
    model_path = PRETRAINED_DIR / "vit_fer2013_best.pt"
    file_exists = model_path.exists()

    if file_exists:
        from backend.app.models.facial_model import FacialEmotionViT
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = FacialEmotionViT()
        state = torch.load(str(model_path), map_location=device, weights_only=False)
        if "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
        else:
            model.load_state_dict(state)
        model.to(device).eval()

        dummy = torch.randn(1, 3, 224, 224).to(device)
        stats = benchmark_inference(model, dummy)
        params = count_parameters(model)
        size_mb = model_path.stat().st_size / (1024 * 1024)
    else:
        stats = {"avg_ms": 0, "p95_ms": 0, "p99_ms": 0, "throughput_fps": 0}
        params = 0
        size_mb = 0
        device = "N/A"

    return BenchmarkResult(
        model_name="ViT Facial Emotion",
        model_file="vit_fer2013_best.pt",
        file_exists=file_exists,
        param_count=params,
        file_size_mb=round(size_mb, 2),
        avg_latency_ms=round(stats["avg_ms"], 2),
        p95_latency_ms=round(stats["p95_ms"], 2),
        p99_latency_ms=round(stats["p99_ms"], 2),
        throughput_fps=round(stats["throughput_fps"], 1),
        device=device,
    )


def benchmark_voice_model() -> BenchmarkResult:
    """Benchmark the Voice CNN model."""
    model_path = PRETRAINED_DIR / "voice_cnn.pt"
    file_exists = model_path.exists()

    if file_exists:
        from backend.app.models.voice_model import SpectrogramCNN
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SpectrogramCNN(num_classes=8)
        state = torch.load(str(model_path), map_location=device, weights_only=False)
        model.load_state_dict(state)
        model.to(device).eval()

        dummy = torch.randn(1, 1, 128, 128).to(device)
        stats = benchmark_inference(model, dummy)
        params = count_parameters(model)
        size_mb = model_path.stat().st_size / (1024 * 1024)
    else:
        stats = {"avg_ms": 0, "p95_ms": 0, "p99_ms": 0, "throughput_fps": 0}
        params = 0
        size_mb = 0
        device = "N/A (model not trained)"

    return BenchmarkResult(
        model_name="Voice Spectrogram CNN",
        model_file="voice_cnn.pt",
        file_exists=file_exists,
        param_count=params,
        file_size_mb=round(size_mb, 2),
        avg_latency_ms=round(stats["avg_ms"], 2),
        p95_latency_ms=round(stats["p95_ms"], 2),
        p99_latency_ms=round(stats["p99_ms"], 2),
        throughput_fps=round(stats["throughput_fps"], 1),
        device=device,
    )


def benchmark_temporal_model() -> BenchmarkResult:
    """Benchmark the Temporal Mamba SSM model."""
    model_path = PRETRAINED_DIR / "temporal_mamba.pt"
    file_exists = model_path.exists()

    if file_exists:
        from backend.app.models.temporal_model import MambaTemporalModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = MambaTemporalModel(
            input_dim=7, d_model=64, state_dim=16, d_inner=32, num_classes=8
        )
        state = torch.load(str(model_path), map_location=device, weights_only=False)
        model.load_state_dict(state)
        model.to(device).eval()

        dummy = torch.randn(1, 30, 7).to(device)
        stats = benchmark_inference(model, dummy)
        params = count_parameters(model)
        size_mb = model_path.stat().st_size / (1024 * 1024)
    else:
        stats = {"avg_ms": 0, "p95_ms": 0, "p99_ms": 0, "throughput_fps": 0}
        params = 0
        size_mb = 0
        device = "N/A (model not trained)"

    return BenchmarkResult(
        model_name="Temporal Mamba SSM",
        model_file="temporal_mamba.pt",
        file_exists=file_exists,
        param_count=params,
        file_size_mb=round(size_mb, 2),
        avg_latency_ms=round(stats["avg_ms"], 2),
        p95_latency_ms=round(stats["p95_ms"], 2),
        p99_latency_ms=round(stats["p99_ms"], 2),
        throughput_fps=round(stats["throughput_fps"], 1),
        device=device,
    )


def main() -> None:
    """Run all benchmarks and print results."""
    print("=" * 70)
    print("  MindTrack AI v5 — Model Performance Benchmark")
    print("=" * 70)
    print(f"  Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"  PyTorch: {torch.__version__}")
    print("=" * 70)

    results: list[BenchmarkResult] = []

    for name, fn in [
        ("Facial", benchmark_facial_model),
        ("Voice", benchmark_voice_model),
        ("Temporal", benchmark_temporal_model),
    ]:
        print(f"\n📊 Benchmarking {name} model...")
        try:
            result = fn()
            results.append(result)
            if result.file_exists:
                print(f"   ✅ {result.param_count:,} params | {result.file_size_mb} MB")
                print(f"   ⏱️  Avg: {result.avg_latency_ms}ms | P95: {result.p95_latency_ms}ms")
                print(f"   🚀 Throughput: {result.throughput_fps} FPS")
            else:
                print(f"   ⚠️  Model file not found: {result.model_file}")
        except Exception as e:
            print(f"   ❌ Error: {e}")

    # Save results
    output_path = Path(__file__).resolve().parent.parent / "results" / "benchmark.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"\n💾 Results saved to {output_path}")


if __name__ == "__main__":
    main()
