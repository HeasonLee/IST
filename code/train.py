import sys
import time

from torch import nn
from torch.backends import cudnn
from torch.optim.lr_scheduler import MultiStepLR
from tqdm import tqdm

from data_utils import *
from ist import get_model

# bring model to device
name = sys.argv[1]
model = get_model(name)
scale = model.scale
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
device = torch.device('cuda')
cudnn.benchmark = True
torch.set_num_threads(8)
model = nn.DataParallel(model).to(device)

# training settings
batch_size = 64
data_augment = 80
patch_size = 64 * scale
data_path = '../data/'
save_path = '../save/'
log_path = '../log/'
train_dataset = 'DIV2K' if name.split('_x')[0] == 'IST-light*' else 'DF2K'  # DIV2K, DF2K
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
train_dataloader, valid_dataloaders = create_datasets(batch_size, patch_size, scale,
                                                      data_path, train_dataset, data_augment)

# get loss and optimizer
loss_func = nn.L1Loss()
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=gamma)
start_epoch = 1

# use the last saved model to auto-resume training
for i in range(epochs, 0, -1):
    s = f'save/{name}_{i}.pth'
    if os.path.exists(s):
        start_epoch = i + 1
        print(f'loading {s}')
        ckpt = torch.load(s)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        break

# use pretrained model
if pretrain is not None:
    if os.path.exists(pretrain):
        print(f'loading {pretrain}')
        ckpt = torch.load(pretrain)
        del ckpt['model_state_dict']['module.last_conv.weight']
        del ckpt['model_state_dict']['module.last_conv.bias']
        model.load_state_dict(ckpt['model_state_dict'], strict=False)

# train
timer_start = time.time()
for epoch in range(start_epoch, epochs + 1):
    epoch_loss = 0.0
    model = model.train()
    opt_lr = scheduler.get_last_lr()
    print('##==========={}-training, Epoch: {}, lr: {} =============##'.format('fp32', epoch, opt_lr))
    avg_loss = 0
    for iter, batch in enumerate(train_dataloader):
        print(1)
        optimizer.zero_grad()
        lr, hr = batch
        lr, hr = lr.to(device), hr.to(device)
        sr = model(lr)
        loss = loss_func(sr, hr)
        loss.backward()
        optimizer.step()
        epoch_loss += float(loss)
        if (iter + 1) % log_every == 0:
            cur_steps = (iter + 1) * batch_size
            total_steps = len(train_dataloader.dataset)
            fill_width = math.ceil(math.log10(total_steps))
            cur_steps = str(cur_steps).zfill(fill_width)
            epoch_width = math.ceil(math.log10(epochs))
            cur_epoch = str(epoch).zfill(epoch_width)
            avg_loss = epoch_loss / (iter + 1)
            timer_end = time.time()
            duration = timer_end - timer_start
            timer_start = timer_end
            print('Epoch:{}, {}/{}, loss: {:.4f}, time: {:.3f}'.format(cur_epoch, cur_steps, total_steps,
                                                                       avg_loss, duration))

    # test and write log file
    if epoch % test_every == 0:
        out_file = open(log_path + f'{name}_log.txt', 'a')
        out_file.write(f'{epoch} {avg_loss} ')
        torch.set_grad_enabled(False)
        model = model.eval()
        for valid_dataloader in valid_dataloaders:
            avg_psnr, avg_ssim = 0.0, 0.0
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
            out_file.write(f'{avg_psnr}/{avg_ssim} ')
        out_file.write('\n')
        out_file.close()
        sys.stdout.flush()
        torch.set_grad_enabled(True)

    # save model
    if epoch % save_every == 0:
        torch.set_grad_enabled(False)
        model = model.eval()
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
        }, save_path + f'{name}_{epoch}.pth')
        sys.stdout.flush()
        torch.set_grad_enabled(True)

    scheduler.step()
