import torch
import torch.nn as nn
import torchvision
import sys
from data_utils import *
from schan import get_model

name = sys.argv[1]
in_path = '../demo/input/'
out_path = '../demo/output/'
pth_path = f'../save/{name}_500.pth'

# bring model to device
model = get_model(name)
scale = model.scale
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
device = torch.device('cuda')
torch.backends.cudnn.benchmark = True
torch.set_num_threads(8)
model = nn.DataParallel(model).to(device)
dict1 = torch.load(pth_path)['model_state_dict']

# dict2 = dict()
# for key in dict1:
#     key2 = 'module.' + key
#     dict2[key2] = dict1[key]
model.load_state_dict(dict1)
torch.set_grad_enabled(False)
model.eval()
name = os.listdir(in_path)
for name1 in name:
    in_name = os.path.join(in_path, name1)
    out_name = os.path.join(out_path, name1)
    X = torchvision.io.read_image(in_name).cuda()
    X = torch.unsqueeze(X, 0).float()
    if X.shape[1] == 1:
        X = torch.cat([X, X, X], dim=1)
    Y = model(X)
    Y = torch.clip_(Y, 0, 255)
    Y = torch.squeeze(Y).byte()
    torchvision.io.write_png(Y.cpu(), out_name)
    print(out_name)
    del X, Y
