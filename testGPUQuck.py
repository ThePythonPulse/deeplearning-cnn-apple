#!/usr/bin/env python3
"""
Quick GPU Test - Fast verification for RTX 5090
"""
import torch
import sys

print("="*60)
print("QUICK GPU TEST")
print("="*60)

# PyTorch version
print(f"\n1. PyTorch: {torch.__version__}")

# CUDA
cuda_available = torch.cuda.is_available()
print(f"2. CUDA Available: {cuda_available}")

if not cuda_available:
    print("\n❌ CUDA NOT AVAILABLE")
    print("Cannot proceed with GPU training")
    sys.exit(1)

print(f"3. CUDA Version: {torch.version.cuda}")

# GPU
gpu_name = torch.cuda.get_device_name(0)
print(f"4. GPU: {gpu_name}")

if "5090" in gpu_name:
    print("   ✓ RTX 5090 detected!")

# Compute capability
cap = torch.cuda.get_device_capability(0)
print(f"5. Compute Capability: {cap[0]}.{cap[1]}")

# Memory
mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"6. GPU Memory: {mem_gb:.2f} GB")

# Quick tensor test
print(f"\n7. Testing GPU operations...")
try:
    x = torch.randn(1000, 1000).cuda()
    y = torch.matmul(x, x.T)
    result = y.sum().item()
    print(f"   ✓ GPU operations work!")
    print(f"   ✓ Test result: {result:.2e}")
    del x, y
    torch.cuda.empty_cache()
except RuntimeError as e:
    print(f"   ❌ GPU operations FAILED")
    print(f"   Error: {str(e)[:100]}...")
    if "no kernel image" in str(e):
        print(f"\n   This is the RTX 5090 sm_120 issue")
        print(f"   Your PyTorch version doesn't have kernels for compute capability 12.0")
        print(f"   Need PyTorch 2.7+ with CUDA 12.4+")
    sys.exit(1)

print("\n" + "="*60)
print("✓✓✓ GPU IS READY FOR TRAINING")
print("="*60)
print("\nRun: jupyter notebook stock_cnn_pytorch_v5.ipynb")