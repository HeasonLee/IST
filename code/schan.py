import math
import torch
import torch.nn as nn
from torch.nn import init as init
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm
import einops


class MeanShift(nn.Conv2d):
    def __init__(self, rgb_range=255, rgb_mean=(0.4488, 0.4371, 0.4040), rgb_std=(1.0, 1.0, 1.0), sign=-1):
        super(MeanShift, self).__init__(3, 3, 1)
        std = torch.Tensor(rgb_std)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)
        self.bias.data = sign * rgb_range * torch.Tensor(rgb_mean) / std
        for p in self.parameters():
            p.requires_grad = False


def default_init_weights(module_list, scale=1, bias_fill=0, **kwargs):
    if not isinstance(module_list, list):
        module_list = [module_list]
    for module in module_list:
        for m in module.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, **kwargs)
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.fill_(bias_fill)
            elif isinstance(m, nn.Linear):
                init.kaiming_normal_(m.weight, **kwargs)
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.fill_(bias_fill)
            elif isinstance(m, _BatchNorm):
                init.constant_(m.weight, 1)
                if m.bias is not None:
                    m.bias.data.fill_(bias_fill)


class SCHG(nn.Module):
    def __init__(self, ch, schg_ch):
        super(SCHG, self).__init__()
        self.proj_1 = nn.Conv2d(ch, schg_ch, 1)
        self.activation = nn.GELU()
        self.pointwise = nn.Conv2d(schg_ch, schg_ch, 1)
        self.depthwise1 = nn.Conv2d(schg_ch, schg_ch, 5, padding=2, groups=schg_ch)
        self.depthwise2 = nn.Conv2d(schg_ch, schg_ch, 5, padding=2, groups=schg_ch)
        self.proj_2 = nn.Conv2d(schg_ch, ch, 1)
        self.pixel_norm = nn.LayerNorm(ch)
        default_init_weights([self.pixel_norm], 0.1)

    def forward(self, x):
        shortcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.pointwise(x)
        x1 = self.depthwise1(x)
        x2 = self.depthwise2(x)
        x = x1 * x2
        x = self.proj_2(x)
        x = x + shortcut

        x = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x = self.pixel_norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()  # (B, C, H, W)

        return x


class SCHAB(nn.Module):
    def __init__(self, win_ch, ch, head, schg_ch, tok_size, win_size, win_shift):
        super(SCHAB, self).__init__()
        self.win_ch = win_ch
        self.ch = ch
        self.head = head
        self.schg_ch = schg_ch
        self.tok_size = tok_size
        self.win_size = win_size
        self.win_shift = win_shift

        self.schg1 = SCHG(ch, schg_ch)
        self.schg2 = SCHG(ch, schg_ch)
        self.project_in1 = nn.Conv2d(ch, 2 * ch, 1)
        self.project_in2 = nn.Conv2d(ch, ch, 1)
        self.project_out1 = nn.Conv2d(ch, ch, 1)
        self.project_out2 = nn.Conv2d(ch, ch, 1)
        self.batch_norm1 = nn.BatchNorm2d(2 * ch)
        self.batch_norm2 = nn.BatchNorm2d(ch)
        self.unshuffle = nn.ModuleList([nn.PixelUnshuffle(s) for s in self.tok_size])
        self.shuffle = nn.ModuleList([nn.PixelShuffle(s) for s in self.tok_size])

    def forward(self, x):
        _, ch, h, w = x.shape

        # the first SCHG
        x = self.schg1(x)

        # AEB and the first FEB
        shortcut = x
        x = self.project_in1(x)
        x = self.batch_norm1(x)
        x = torch.split(x, [2 * c for c in self.win_ch], dim=1)
        xs = []
        attens = []
        for i in range(self.head):
            x1 = x[i]
            if self.win_shift[i] > 0:
                x1 = torch.roll(x1, shifts=(self.win_shift[i], self.win_shift[i]), dims=(2, 3))
            if self.tok_size[i] > 1:
                x1 = self.unshuffle[i](x1)
            x1 = torch.split(x1, [x1.shape[1] // 2] * 2, dim=1)
            q = einops.rearrange(x1[0], 'b c (h dh) (w dw) -> (b h w) (dh dw) c',
                                 dh=self.win_size[i] // self.tok_size[i], dw=self.win_size[i] // self.tok_size[i])
            v = einops.rearrange(x1[1], 'b c (h dh) (w dw) -> (b h w) (dh dw) c',
                                 dh=self.win_size[i] // self.tok_size[i], dw=self.win_size[i] // self.tok_size[i])
            atten = torch.softmax(q @ torch.transpose(q, -2, -1), dim=-1)
            attens.append(atten)
            x1 = atten @ v
            x1 = einops.rearrange(x1, '(b h w) (dh dw) c-> b c (h dh) (w dw)',
                                  h=h // self.win_size[i], w=w // self.win_size[i],
                                  dh=self.win_size[i] // self.tok_size[i], dw=self.win_size[i] // self.tok_size[i])
            if self.tok_size[i] > 1:
                x1 = self.shuffle[i](x1)
            if self.win_shift[i] > 0:
                x1 = torch.roll(x1, shifts=(-self.win_shift[i], -self.win_shift[i]), dims=(2, 3))
            xs.append(x1)
        x = torch.cat(xs, dim=1)
        x = self.project_out1(x)
        x += shortcut

        # the second SCHG
        x = self.schg2(x)

        # the second FEB
        shortcut = x
        x = self.project_in2(x)
        x = self.batch_norm2(x)
        x = torch.split(x, self.win_ch, dim=1)
        xs.clear()
        for i in range(self.head):
            x1 = x[i]
            if self.win_shift[i] > 0:
                x1 = torch.roll(x1, shifts=(self.win_shift[i], self.win_shift[i]), dims=(2, 3))
            if self.tok_size[i] > 1:
                x1 = self.unshuffle[i](x1)
            v = einops.rearrange(x1, 'b c (h dh) (w dw) -> (b h w) (dh dw) c',
                                 dh=self.win_size[i] // self.tok_size[i], dw=self.win_size[i] // self.tok_size[i])
            x1 = attens[i] @ v
            x1 = einops.rearrange(x1, '(b h w) (dh dw) c-> b c (h dh) (w dw)',
                                  h=h // self.win_size[i], w=w // self.win_size[i],
                                  dh=self.win_size[i] // self.tok_size[i], dw=self.win_size[i] // self.tok_size[i])
            if self.tok_size[i] > 1:
                x1 = self.shuffle[i](x1)
            if self.win_shift[i] > 0:
                x1 = torch.roll(x1, shifts=(-self.win_shift[i], -self.win_shift[i]), dims=(2, 3))
            xs.append(x1)
        x = torch.cat(xs, dim=1)
        x = self.project_out2(x)
        x += shortcut

        return x


class SCHAN(nn.Module):
    def __init__(self, win_ch, ch, head, schg_ch, tok_size, win_size, win_shift, block_num, scale):
        super(SCHAN, self).__init__()

        self.win_ch = win_ch
        self.ch = ch
        self.head = head
        self.schg_ch = schg_ch
        self.tok_size = tok_size
        self.win_size = win_size
        self.win_shift = win_shift
        self.block_num = block_num
        self.scale = scale

        self.head_conv = nn.Conv2d(3, ch, 3, 1, 1)
        self.tail_conv = nn.Conv2d(ch, 3 * scale ** 2, 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(scale)
        self.sub_mean = MeanShift(sign=-1)
        self.add_mean = MeanShift(sign=1)

        body = []
        for i in range(block_num):
            if i % 2 == 0:
                body.append(SCHAB(win_ch, ch, head, schg_ch, tok_size, win_size, 6 * [0]))
            else:
                body.append(SCHAB(win_ch, ch, head, schg_ch, tok_size, win_size, win_shift))
        self.body = nn.Sequential(*body)

    def forward(self, x):
        H, W = x.shape[2:]
        x = self.check_image_size(x)

        x = self.sub_mean(x)
        shortcut_r, shortcut_g, shortcut_b = torch.split(x, [1] * 3, dim=1)
        x = self.head_conv(x)
        shortcut = x
        x = self.body(x)
        x += shortcut
        x = self.tail_conv(x)
        x += torch.cat([shortcut_r] * self.scale ** 2 +
                          [shortcut_g] * self.scale ** 2 +
                          [shortcut_b] * self.scale ** 2, dim=1)  # LFC
        x = self.pixel_shuffle(x)
        x = self.add_mean(x)

        return x[:, :, 0:H * self.scale, 0:W * self.scale]

    def check_image_size(self, x):
        _, _, h, w = x.size()
        wsize = self.win_size[0]
        for i in range(1, len(self.win_size)):
            wsize = wsize * self.win_size[i] // math.gcd(wsize, self.win_size[i])
        mod_pad_h = (wsize - h % wsize) % wsize
        mod_pad_w = (wsize - w % wsize) % wsize
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x


def get_model(name):
    name = name.split('_x')
    scale = int(name[1])
    name = name[0]
    win_ch = [30 if name == 'SCHAN' else 10] * 6
    ch = sum(win_ch)
    head = len(win_ch)
    schg_ch = 360
    if 'light' in name:
        schg_ch = 97
    elif 'tiny' in name:
        schg_ch = 77
    tok_size = [1, 1, 1, 4, 2, 1]
    win_size = [4, 8, 16, 16, 16, 16]
    win_shift = [win_size[i] // 2 for i in range(head)]
    block_num = 12
    if 'light' in name:
        block_num = 8
    elif 'tiny' in name:
        block_num = 4
    return SCHAN(win_ch, ch, head, schg_ch, tok_size, win_size, win_shift, block_num, scale)
