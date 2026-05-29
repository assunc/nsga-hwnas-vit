import torch.nn as nn
class depthwise_separable_conv(nn.Module):
 def __init__(self, nin,nout,expansion,stride,kernel_size):
   super(depthwise_separable_conv, self).__init__()
   hidden_dim = round(nin * expansion)
   self.depthwise = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=1,stride = stride, groups=hidden_dim)
   self.pointwise = nn.Conv2d(hidden_dim, nout, kernel_size=1)

 def forward(self, x):
   out = self.depthwise(x)
   out = self.pointwise(out)
   return out

#code from https://github.com/seungjunlee96/Depthwise-Separable-Convolution_Pytorch
