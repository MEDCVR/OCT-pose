from models import Pseudo3DResNet
import torch

pseudo3d = Pseudo3DResNet(28, 3)
pseudo3d.to('cuda')

in_tensor = torch.rand((1, 1, 28, 1152, 1936)).to('cuda')

out_tensor = pseudo3d(in_tensor)
n=2