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

    start = perf_counter()
    print(f"Device Type: {device}")
    x = torch.randn(1000, 1000, device=device)
    y = x @ x
    if cuda_available:
        torch.cuda.synchronize()  # waits for GPU to finish
    end = perf_counter()
    print(y.device, y.shape)
    print(f"Time to run test matmul: {round(end-start,2)}s")


if __name__ == "__main__":
    main()
