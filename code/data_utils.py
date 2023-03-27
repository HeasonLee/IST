import os
import sys
from torch.utils.data import DataLoader
import torch.nn as nn
import random
import numpy as np
import math
import imageio
import torch
from pytorch_msssim import ssim
import torch.utils.data as data
import skimage.color as sc
import os
from tqdm import tqdm
import logging
import time
import importlib
import glob
from torch.optim.lr_scheduler import MultiStepLR, StepLR


def rgb_to_ycbcr(image: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(image):
        raise TypeError("Input type is not a torch.Tensor. Got {}".format(type(image)))
    if len(image.shape) < 3 or image.shape[-3] != 3:
        raise ValueError("Input size must have a shape of (*, 3, H, W). Got {}".format(image.shape))
    image = image / 255.  ## image in range (0, 1)
    r: torch.Tensor = image[..., 0, :, :]
    g: torch.Tensor = image[..., 1, :, :]
    b: torch.Tensor = image[..., 2, :, :]
    y: torch.Tensor = 65.481 * r + 128.553 * g + 24.966 * b + 16.0
    cb: torch.Tensor = -37.797 * r + -74.203 * g + 112.0 * b + 128.0
    cr: torch.Tensor = 112.0 * r + -93.786 * g + -18.214 * b + 128.0
    return torch.stack((y, cb, cr), -3)


def calc_psnr(sr, hr):
    sr, hr = sr.double(), hr.double()
    diff = (sr - hr) / 255.00
    mse = diff.pow(2).mean()
    psnr = -10 * math.log10(mse)
    return float(psnr)


def calc_ssim(sr, hr):
    ssim_val = ssim(sr, hr, size_average=True)
    return float(ssim_val)


def ndarray2tensor(ndarray_hwc):
    ndarray_chw = np.ascontiguousarray(ndarray_hwc.transpose((2, 0, 1)))
    tensor = torch.from_numpy(ndarray_chw).float()
    return tensor


class Benchmark(data.Dataset):
    def __init__(self, HR_folder, LR_folder, scale=2, colors=1):
        super(Benchmark, self).__init__()
        self.HR_folder = HR_folder
        self.LR_folder = LR_folder

        self.img_postfix = '.png'
        self.scale = scale
        self.colors = colors

        self.nums_dataset = 0

        self.hr_filenames = []
        self.lr_filenames = []
        ## generate dataset
        tags = os.listdir(self.HR_folder)
        for tag in tags:
            hr_filename = os.path.join(self.HR_folder, tag)
            lr_filename = os.path.join(self.LR_folder, 'X{}'.format(scale),
                                       tag.replace('.png', 'x{}.png'.format(self.scale)))
            self.hr_filenames.append(hr_filename)
            self.lr_filenames.append(lr_filename)
        self.nums_trainset = len(self.hr_filenames)
        ## if store in ram
        self.hr_images = []
        self.lr_images = []

        LEN = len(self.hr_filenames)
        for i in range(LEN):
            lr_image, hr_image = imageio.imread(self.lr_filenames[i], pilmode="RGB"), imageio.imread(
                self.hr_filenames[i], pilmode="RGB")
            if self.colors == 1:
                lr_image, hr_image = sc.rgb2ycbcr(lr_image)[:, :, 0:1], sc.rgb2ycbcr(hr_image)[:, :, 0:1]
            self.hr_images.append(hr_image)
            self.lr_images.append(lr_image)

    def __len__(self):
        return len(self.hr_filenames)

    def __getitem__(self, idx):
        # get whole image, store in ram by default
        lr, hr = self.lr_images[idx], self.hr_images[idx]
        lr_h, lr_w, _ = lr.shape
        hr = hr[0:lr_h * self.scale, 0:lr_w * self.scale, :]
        lr, hr = ndarray2tensor(lr), ndarray2tensor(hr)
        return lr, hr


def crop_patch(lr, hr, patch_size, scale, augment=True):
    # crop patch randomly
    lr_h, lr_w, _ = lr.shape
    hp = patch_size
    lp = patch_size // scale
    lx, ly = random.randrange(0, lr_w - lp + 1), random.randrange(0, lr_h - lp + 1)
    hx, hy = lx * scale, ly * scale
    lr_patch, hr_patch = lr[ly:ly+lp, lx:lx+lp, :], hr[hy:hy+hp, hx:hx+hp, :]
    # augment data
    if augment:
        hflip = random.random() > 0.5
        vflip = random.random() > 0.5
        rot90 = random.random() > 0.5
        if hflip: lr_patch, hr_patch = lr_patch[:, ::-1, :], hr_patch[:, ::-1, :]
        if vflip: lr_patch, hr_patch = lr_patch[::-1, :, :], hr_patch[::-1, :, :]
        if rot90: lr_patch, hr_patch = lr_patch.transpose(1,0,2), hr_patch.transpose(1,0,2)
        # numpy to tensor
    lr_patch, hr_patch = ndarray2tensor(lr_patch), ndarray2tensor(hr_patch)
    return lr_patch, hr_patch


class DIV2K(data.Dataset):
    def __init__(
            self, HR_folder, LR_folder, CACHE_folder,
            train=True, augment=True, scale=2, colors=1,
            patch_size=96, repeat=168, train_dataset='DIV2K'
    ):
        super(DIV2K, self).__init__()
        self.HR_folder = HR_folder
        self.LR_folder = LR_folder
        self.augment = augment
        self.img_postfix = '.png'
        self.scale = scale
        self.colors = colors
        self.patch_size = patch_size
        self.repeat = repeat
        self.nums_trainset = 0
        self.train = train
        self.cache_dir = CACHE_folder

        ## for raw png images
        self.hr_filenames = []
        self.lr_filenames = []
        ## for numpy array data
        self.hr_npy_names = []
        self.lr_npy_names = []
        ## store in ram
        self.hr_images = []
        self.lr_images = []

        ## generate dataset

        for i in range(1, 801):
            idx = str(i).zfill(4)
            hr_filename = os.path.join(self.HR_folder, idx + self.img_postfix)
            lr_filename = os.path.join(self.LR_folder, 'X{}'.format(self.scale),
                                       idx + 'x{}'.format(self.scale) + self.img_postfix)
            self.hr_filenames.append(hr_filename)
            self.lr_filenames.append(lr_filename)
        if train_dataset == 'DF2K':
            for i in range(1, 2651):
                idx = str(i).zfill(6)
                hr_filename = os.path.join(self.HR_folder, idx + self.img_postfix)
                lr_filename = os.path.join(self.LR_folder, 'X{}'.format(self.scale),
                                           idx + 'x{}'.format(self.scale) + self.img_postfix)
                self.hr_filenames.append(hr_filename)
                self.lr_filenames.append(lr_filename)
        self.nums_trainset = len(self.hr_filenames)

        LEN = self.nums_trainset
        hr_dir = os.path.join(self.cache_dir, 'HR')
        lr_dir = os.path.join(self.cache_dir, 'X{}'.format(self.scale))
        if not os.path.exists(hr_dir):
            os.makedirs(hr_dir)
        else:
            for i in range(LEN):
                hr_npy_name = self.hr_filenames[i].split('/')[-1].replace('.png', '.npy')
                hr_npy_name = os.path.join(hr_dir, hr_npy_name)
                self.hr_npy_names.append(hr_npy_name)

        if not os.path.exists(lr_dir):
            os.makedirs(lr_dir)
        else:
            for i in range(LEN):
                lr_npy_name = self.lr_filenames[i].split('/')[-1].replace('.png', '.npy')
                lr_npy_name = os.path.join(lr_dir, lr_npy_name)
                self.lr_npy_names.append(lr_npy_name)

    def __len__(self):
        if self.train:
            return self.nums_trainset * self.repeat
        else:
            return self.nums_trainset

    def __getitem__(self, idx):
        # get periodic index
        idx = idx % self.nums_trainset
        # get whole image
        hr, lr = np.load(self.hr_npy_names[idx]), np.load(self.lr_npy_names[idx])
        if self.train:
            train_lr_patch, train_hr_patch = crop_patch(lr, hr, self.patch_size, self.scale, self.augment)
            return train_lr_patch, train_hr_patch
        return lr, hr


def create_datasets(batch_size, patch_size, scale, data_path, train_dataset, data_augment):
    colors = 3
    threads = 8
    div2k = DIV2K(
        os.path.join(data_path, 'DIV2K/DIV2K_train_HR'),
        os.path.join(data_path, 'DIV2K/DIV2K_train_LR_bicubic'),
        os.path.join(data_path, 'div2k_train'),
        train=True,
        augment=True,
        scale=scale,
        colors=colors,
        patch_size=patch_size,
        repeat=data_augment,
        train_dataset=train_dataset
    )
    train_dataloader = DataLoader(dataset=div2k, num_workers=threads, batch_size=batch_size, shuffle=True, pin_memory=True, drop_last=True)

    valid_dataloaders = []
    set5_hr_path = os.path.join(data_path, 'benchmark/Set5/HR')
    set5_lr_path = os.path.join(data_path, 'benchmark/Set5/LR_bicubic')
    set5 = Benchmark(set5_hr_path, set5_lr_path, scale=scale, colors=colors)
    valid_dataloaders += [{'name': 'Set5', 'dataloader': DataLoader(dataset=set5, batch_size=1, shuffle=False)}]
    set14_hr_path = os.path.join(data_path, 'benchmark/Set14/HR')
    set14_lr_path = os.path.join(data_path, 'benchmark/Set14/LR_bicubic')
    set14 = Benchmark(set14_hr_path, set14_lr_path, scale=scale, colors=colors)
    valid_dataloaders += [{'name': 'Set14', 'dataloader': DataLoader(dataset=set14, batch_size=1, shuffle=False)}]
    b100_hr_path = os.path.join(data_path, 'benchmark/BSD100/HR')
    b100_lr_path = os.path.join(data_path, 'benchmark/BSD100/LR_bicubic')
    b100  = Benchmark(b100_hr_path, b100_lr_path, scale=scale, colors=colors)
    valid_dataloaders += [{'name': 'BSD100', 'dataloader': DataLoader(dataset=b100, batch_size=1, shuffle=False)}]
    u100_hr_path = os.path.join(data_path, 'benchmark/Urban100/HR')
    u100_lr_path = os.path.join(data_path, 'benchmark/Urban100/LR_bicubic')
    u100  = Benchmark(u100_hr_path, u100_lr_path, scale=scale, colors=colors)
    valid_dataloaders += [{'name': 'Urban100', 'dataloader': DataLoader(dataset=u100, batch_size=1, shuffle=False)}]
    manga_hr_path = os.path.join(data_path, 'benchmark/Manga109/HR')
    manga_lr_path = os.path.join(data_path, 'benchmark/Manga109/LR_bicubic')
    manga = Benchmark(manga_hr_path, manga_lr_path, scale=scale, colors=colors)
    valid_dataloaders += [{'name': 'Manga109', 'dataloader': DataLoader(dataset=manga, batch_size=1, shuffle=False)}]
    
    if len(valid_dataloaders) == 0:
        print('select no dataset for evaluation!')
    else:
        selected = ''
        for i in range(len(valid_dataloaders)):
            selected += ", " + valid_dataloaders[i]['name']
        print('select {} for evaluation! '.format(selected))
    return train_dataloader, valid_dataloaders
