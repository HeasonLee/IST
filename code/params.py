import sys
from ptflops import get_model_complexity_info as info
from schan import SCHAN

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
net0 = SCHAN(win_ch, ch, head, schg_ch, tok_size, win_size, win_shift, 0, scale)
net1 = SCHAN(win_ch, ch, head, schg_ch, tok_size, win_size, win_shift, 1, scale)
out_h = 720
out_w = 1280
in_h = out_h // scale
if in_h % 16 != 0:
    in_h = (in_h // 16 + 1) * 16
in_w = out_w // scale
if in_w % 16 != 0:
    in_w = (in_w // 16 + 1) * 16
print('input size:', in_h, in_w)

_, params0 = info(net0, (3, in_h, in_w), as_strings=False,
                  print_per_layer_stat=False, verbose=False)
_, params1 = info(net1, (3, in_h, in_w), as_strings=False,
                  print_per_layer_stat=False, verbose=False)
net_params = params0 + block_num * (params1 - params0)
print('Params:', net_params, '=', round(net_params/1e3, 1), 'K')
