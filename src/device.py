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


if __name__ == "__main__":

    print(f"Device: {get_device()}")
    print(f"Device with force_cpu flag: {get_device(force_cpu=True)}")
