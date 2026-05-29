import torch
import numpy as np

if __name__ == "__main__":
    x = torch.empty(2, 3)
    print(x)
    x = torch.rand(2, 3)
    print(x)
    x = torch.zeros(2, 3)
    print(x)
    x = torch.tensor([[1, 2, 3, 4], [2, 4, 4, 4]])
    print(x)
    num = np.array([[4, 5, 6], [1, 2, 3]])
    x = torch.from_numpy(num)
    print(x)
    print(x.shape, x.dtype, x.device)
    z = x * x
    print(z)
    z = torch.add(x, x)
    print(z)
    z = z.view(6)
    print(z)
    z = z.reshape(3, 2)
    print(z)
    z = z.numpy()
    print(z)
    x = torch.tensor(2.0, requires_grad=True)
    y = x**2 + x * 3 + 1
    y.backward()
    print(x.grad.item())
