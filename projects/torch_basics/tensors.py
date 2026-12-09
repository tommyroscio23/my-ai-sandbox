import torch
import numpy as np
from src.device import get_device

data = [[1, 2], [3, 4]]
x_data = torch.tensor(data)

np_array = np.array(data)
x_np = torch.from_numpy(np_array)  # tensor from np array

x_ones = torch.ones_like(x_data)  # copying a tensor w its properties
print(x_ones)

x_rand = torch.rand_like(x_data, dtype=torch.float)  # copy and overrides dtype
print(x_rand)

shape = (2, 3)
rand_tensor = torch.rand(shape)
ones_tensor = torch.ones(shape)
zeros_tensor = torch.zeros(shape)
print(f"Random Tensor: \n{rand_tensor}\n")
print(f"Ones Tensor: \n{ones_tensor}\n")
print(f"Zeros Tensor: \n{zeros_tensor}\n")

tensor = torch.rand(3, 4)
print(f"Tensor shape:{tensor.shape}")
print(f"Tensor data type: {tensor.dtype}")
print(f"Tensor device: {tensor.device}")

a = torch.rand(2, 2, device=get_device())
b = torch.rand(2, 2)
# c = a + b

b_device = b.to(device=get_device())  # moving to another device

# numpy-like indexing
tensor = torch.ones(4, 4)
print(f"First row: {tensor[0]}")
print(f"First column: {tensor[:, 0]}")
print(f"Last column: {tensor[:, -1]}")
tensor[:, 1] = 0
print(tensor)

t1 = torch.cat([a, b], dim=1)  # concatenate tensors

# these matrix multiplications have the same result
y1 = tensor @ tensor.T  # tensor.T = transpose
print(y1)

y2 = tensor.matmul(tensor.T)
print(y2)

y3 = torch.rand_like(y1)
torch.matmul(tensor, tensor.T, out=y3)
print(y3)
