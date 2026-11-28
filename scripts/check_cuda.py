"""Check the release's PyTorch build and execute a tiny operation on the selected GPU."""
import torch


def main():
    print(f"PyTorch {torch.__version__}; built for CUDA {torch.version.cuda}")
    if str(torch.__version__) != "2.1.1+cu121" or torch.version.cuda != "12.1":
        raise SystemExit("Expected PyTorch 2.1.1+cu121. Install requirements.txt in the active Python 3.11 environment.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA build installed but no usable GPU. Check the NVIDIA driver, GPU access and CUDA_VISIBLE_DEVICES.")
    x = torch.arange(4, device="cuda:0", dtype=torch.float32)
    if (x * x).sum().item() != 14.0:
        raise SystemExit("Unexpected CUDA result.")
    print(f"PASS CUDA: {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()
