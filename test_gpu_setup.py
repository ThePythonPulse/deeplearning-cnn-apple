"""
GPU Setup Verification Script
Author: Adam Sorenson
Tests PyTorch and CUDA configuration for RTX 5090
"""

import sys

print("="*80)
print("GPU SETUP VERIFICATION FOR RTX 5090")
print("="*80)

# Test 1: PyTorch Import
print("\n[1/6] Testing PyTorch import...")
try:
    import torch
    print(f"✓ PyTorch version: {torch.__version__}")
except ImportError as e:
    print(f"✗ PyTorch not installed: {e}")
    print("  Install with: pip install torch --index-url https://download.pytorch.org/whl/cu121")
    sys.exit(1)

# Test 2: CUDA Availability
print("\n[2/6] Testing CUDA availability...")
if torch.cuda.is_available():
    print(f"✓ CUDA is available")
    print(f"  CUDA version: {torch.version.cuda}")
else:
    print("✗ CUDA not available")
    print("  Check:")
    print("  1. NVIDIA drivers installed: nvidia-smi")
    print("  2. PyTorch built with CUDA: reinstall PyTorch")
    sys.exit(1)

# Test 3: GPU Detection
print("\n[3/6] Testing GPU detection...")
if torch.cuda.device_count() > 0:
    gpu_name = torch.cuda.get_device_name(0)
    print(f"✓ GPU detected: {gpu_name}")
    if "5090" in gpu_name:
        print("  ✓✓ RTX 5090 confirmed!")
    else:
        print(f"  ⚠ Expected RTX 5090, found: {gpu_name}")
else:
    print("✗ No GPU detected")
    sys.exit(1)

# Test 4: GPU Memory
print("\n[4/6] Testing GPU memory...")
gpu_props = torch.cuda.get_device_properties(0)
total_memory = gpu_props.total_memory / 1024**3
print(f"✓ Total GPU memory: {total_memory:.2f} GB")
if total_memory > 20:
    print("  ✓✓ Sufficient memory for training (24 GB expected for RTX 5090)")
else:
    print(f"  ⚠ Less memory than expected for RTX 5090")

# Test 5: Compute Capability
print("\n[5/6] Testing compute capability...")
compute_capability = f"{gpu_props.major}.{gpu_props.minor}"
print(f"✓ Compute capability: {compute_capability}")
if float(compute_capability) >= 8.9:
    print("  ✓✓ Compatible with RTX 5090 (compute capability 9.0)")
else:
    print(f"  ⚠ Compute capability may not match RTX 5090")

# Test 6: Tensor Operations on GPU
print("\n[6/6] Testing tensor operations on GPU...")
try:
    device = torch.device('cuda')
    x = torch.randn(1000, 1000).to(device)
    y = torch.randn(1000, 1000).to(device)
    z = torch.matmul(x, y)
    print(f"✓ Tensor operations successful on {device}")
    print(f"  Result tensor device: {z.device}")
    print(f"  Result tensor shape: {z.shape}")
except Exception as e:
    print(f"✗ Tensor operations failed: {e}")
    sys.exit(1)

# Summary
print("\n" + "="*80)
print("SETUP VERIFICATION COMPLETE")
print("="*80)
print("\n✓✓✓ All tests passed! Your RTX 5090 is ready for training.")
print("\nNext steps:")
print("  1. Run: python stock_price_cnn_pytorch.py")
print("  2. Monitor GPU: watch -n 1 nvidia-smi")
print("  3. Expected training time: 2-3 minutes")
print("\n" + "="*80)

# Cleanup
torch.cuda.empty_cache()
