import argparse
from time import perf_counter
import torch


def get_device(force_cpu: bool = False) -> torch.device:
    """
    Returns a device type based on cuda or mps availability on a machine
    """

    if force_cpu:
        return torch.device("cpu")

    cuda_available = torch.cuda.is_available()
    mps_available = torch.backends.mps.is_available()

    if cuda_available:
        device = "cuda"
    elif mps_available:
        device = "mps"
    else:
        device = "cpu"

    return torch.device(device)


def main() -> None:
    """
    Runs check to see what device type is supported on the machine, and benchmarks device
    using matmuls.

    Order is: cuda > mps > cpu

    --cpu CL argument forces the machine to use CPU as device.

    """

    # Setting --cpu CL argument parsing for the get_device() function
    parser = argparse.ArgumentParser(
        description="Check torch device and run a matmul benchmark"
    )
    parser.add_argument(
        "--cpu", action="store_true", help="force CPU even if a GPU is available"
    )
    args = parser.parse_args()

    cuda_available = torch.cuda.is_available()
    mps_available = torch.backends.mps.is_available()
    device = get_device(force_cpu=args.cpu)
    print(f"Device Type: {device}")
    print(f"CUDA is available: {cuda_available}")
    print(f"MPS is available: {mps_available}")

    if device.type == "cuda":
        memory = torch.cuda.get_device_properties(0).total_memory
        memory_GB = int(round(memory / (1024**3), 0))
        print(f"Device name: {torch.cuda.get_device_name(0)}")
        print(f"Device Memory: {memory_GB} GB")

    x = torch.randn(4096, 4096, device=device)
    y = x @ x  # warmup calculation
    if device.type == "cuda":
        torch.cuda.synchronize()  # waits for GPU to finish
    start = perf_counter()
    n = 50
    for _ in range(0, n):
        y = x @ x
    if device.type == "cuda":
        torch.cuda.synchronize()
    end = perf_counter()
    print(y.device, y.shape)
    print(f"Time to run test matmul per calculation: {round((end-start)/n, 5)}s")


if __name__ == "__main__":

    print(f"Device: {get_device()}")
    main()
