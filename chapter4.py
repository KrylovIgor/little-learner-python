import torch

a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

print (a + b)
print (a * b)
print (2*a)
print (a+3)

m = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])  # shape (2, 3)

# Tensor + Python scalar (both orders work)
plus_2 = m + 2.0
plus_2_left = 2.0 + m

# Tensor + 0D scalar tensor
s = torch.tensor(2.0)               # shape ()
print(m * s)                      # shape (2, 3)

t = torch.tensor([-3.0, 0.0, 4.0, 9.0])

sq = torch.square(t)   # tensor([ 9.,  0., 16., 81.])
neg = torch.neg(t)     # tensor([ 3., -0., -4., -9.])
rt = torch.sqrt(t)     # tensor([nan, 0., 2., 3.]) for real float tensor
ab = torch.abs(t)      # tensor([ 3.,  0.,  4.,  9.])