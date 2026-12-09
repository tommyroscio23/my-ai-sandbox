import torch

x = torch.ones(5)
y = torch.zeros(3)
w = torch.randn(5, 3, requires_grad=True)
b = torch.randn(3, requires_grad=True)
z = torch.matmul(x, w) + b
loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)


print(f"Grandient function for z = {z.grad_fn}")
print(f"Gradient function for loss = {loss.grad_fn}")

loss.backward()
print(w.grad)
print(b.grad)


# disabling gradient tracking (on by default for nn Modules, off for tensors)
# two reasons: freeze some parameters, or speeding up computation if you only care
# about forward pass

# Option 1
print(z.requires_grad)
with torch.no_grad():
    z = torch.matmul(x, w) + b
print(z.requires_grad)

# Option 2
z = torch.matmul(x, w) + b
z_det = z.detach()
print(z_det.requires_grad)
