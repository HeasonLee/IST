import sys

from torch import nn
from torch.backends import cudnn
from tqdm import tqdm

from data_utils import *
from ist import get_model

# bring model to device
name = sys.argv[1]
model = get_model(name)
scale = model.scale
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
device = torch.device('cuda')
torch.backends.cudnn.benchmark = True
torch.set_num_threads(8)
model = nn.DataParallel(model).to(device)

# training settings
batch_size = 64
data_augment = 80
patch_size = 64 * scale
# data_path = '/share/lihesong/SR_datasets/'
data_path = '../data/'
save_path = '../save/'
log_path = '../log/'
train_dataset = 'DF2K'  # DIV2K, DF2K
milestones = [250, 400, 425, 450, 475]
learning_rate = 2e-4
gamma = 0.5
epochs = 500
log_every = 100
test_every = 1
save_every = 1
pretrain = None
# use x2 pretrained model to train x3 and x4 models
if scale != 2:
    pretrain = name.replace('_x3', '_x2').replace('_x4', '_x2') + '_500.pth'
if sys.argv[1].split('_')[0] == 'IST':
    batch_size = 32
    data_augment = 10

# get data loader
_, valid_dataloaders = create_datasets(batch_size, patch_size, scale,
                                       data_path, train_dataset, data_augment)

# read latest weight
for i in range(epochs, 0, -1):
    s = f'../save/{name}_{i}.pth'
    if os.path.exists(s):
        start_epoch = i + 1
        print(f'loading {s}')
        ckpt = torch.load(s)
        model.load_state_dict(ckpt['model_state_dict'])
        break

torch.set_grad_enabled(False)
model = model.eval()
for valid_dataloader in valid_dataloaders:
    avg_psnr, avg_ssim = 0.0, 0.0
    name = valid_dataloader['name']
    loader = valid_dataloader['dataloader']
    for lr, hr in tqdm(loader, ncols=80):
        lr, hr = lr.to(device), hr.to(device)
        sr = model(lr)
        # quantize output to [0, 255]
        hr = hr.clamp(0, 255)
        sr = sr.clamp(0, 255)
        # conver to ycbcr
        hr_ycbcr = rgb_to_ycbcr(hr)
        sr_ycbcr = rgb_to_ycbcr(sr)
        hr = hr_ycbcr[:, 0:1, :, :]
        sr = sr_ycbcr[:, 0:1, :, :]
        # crop image for evaluation
        hr = hr[:, :, scale:-scale, scale:-scale]
        sr = sr[:, :, scale:-scale, scale:-scale]
        # calculate psnr and ssim
        psnr = calc_psnr(sr, hr)
        ssim = calc_ssim(sr, hr)
        avg_psnr += psnr
        avg_ssim += ssim
    avg_psnr = round(avg_psnr / len(loader) + 5e-3, 2)
    avg_ssim = round(avg_ssim / len(loader) + 5e-5, 4)
    print(f'{name}: {avg_psnr}/{avg_ssim} ')
