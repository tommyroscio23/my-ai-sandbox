from time import perf_counter
import torch


def main() -> None:
    """
    Runs check to see what device type is supported on the machine.

    Order is: cuda > mps > cpu
    """

    cuda_available = torch.cuda.is_available()
    mps_available = torch.backends.mps.is_available()

    print(f"CUDA is available: {cuda_available}")
    print(f"MPS is available: {mps_available}")

    if cuda_available:
        device = "cuda"
        memory = torch.cuda.get_device_properties(0).total_memory
        memory_GB = int(round(memory / (1024**3), 0))
        print(f"Device name: {torch.cuda.get_device_name(0)}")
        print(f"Device Memory: {memory_GB} GB")

    elif mps_available:
        device = "mps"

    else:
        device = "cpu"

    print(f"Device Type: {device}")
    x = torch.randn(4096, 4096, device=device)
    y = x @ x  # warmup calcuation
    if cuda_available:
        torch.cuda.synchronize()  # waits for GPU to finish

    start = perf_counter()
    n = 50
    for i in range(0, n):
        y = x @ x
    torch.cuda.synchronize()
    end = perf_counter()
    print(y.device, y.shape)
    print(f"Time to run test matmul per calculation: {round((end-start)/n, 5)}s")


if __name__ == "__main__":
    main()
