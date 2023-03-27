import sys

name = sys.argv[1]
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
out_h = 720
out_w = 1280
in_h = out_h // scale
if in_h % 16 != 0:
    in_h = (in_h // 16 + 1) * 16
in_w = out_w // scale
if in_w % 16 != 0:
    in_w = (in_w // 16 + 1) * 16
print('input size:', in_h, in_w)

img_size = in_h * in_w
schg_flops = 2 * ch * schg_ch * img_size  # project
schg_flops += schg_ch * schg_ch * img_size  # point-wise conv
schg_flops += 2 * schg_ch * 5 ** 2 * img_size  # depth-wise conv
schg_flops += schg_ch * img_size  # elem-wise mul
aeb_flops = ch * ch * img_size  # project in Q
for i in range(head):
    t = (win_size[i] // tok_size[i]) ** 2
    c = win_ch[i] * tok_size[i] ** 2
    n = img_size // tok_size[i] ** 2 // t
    aeb_flops += n * ((t + 1) * t // 2) * c  # mat mul
feb_flops = ch * ch * img_size  # project in V
for i in range(head):
    t = (win_size[i] // tok_size[i]) ** 2
    c = win_ch[i] * tok_size[i] ** 2
    n = img_size // tok_size[i] ** 2 // t
    feb_flops += n * t ** 2 * c  # mat-mul
feb_flops += ch * ch * img_size  # project out
net_flops = 3 * ch * 3 ** 2 * img_size  # head conv
net_flops += block_num * (2 * schg_flops + aeb_flops + 2 * feb_flops)  # body
net_flops += ch * (3 * scale ** 2) * 3 ** 2 * img_size  # tail conv
print('FLOPs:', net_flops, '=', round(net_flops/1e9, 1), 'G')
