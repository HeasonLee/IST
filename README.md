# Information-Shared Transformer for Efficient Image Super-Resolution

Hesong Li, [Ying Fu](https://ying-fu.github.io/), Debing Zhang, Xin Yuan, Yong Guo and [Yulun Zhang](http://yulunzhang.com/), "Information-Shared Transformer for Efficient Image Super-Resolution", 2026 accepted by IEEE TPAMI

[paper](https://ieeexplore.ieee.org/abstract/document/11814243) 

---

> **Abstract:** Single-image super-resolution (SR) aims to reconstruct high-resolution details from a low-resolution image. Transformer-based methods have achieved great success on SR by using self-attention operations, but the high computational complexity of the self-attention mechanism hinders their application, especially for lightweight models and high-speed applications. In this paper, we propose an efficient SR Transformer architecture, named information-shared Transformer, by increasing feature diversity and sharing channel and spatial information. Firstly, we design a channel-shared gate to enhance the efficiency of feature conversion between self-attention operations. It represents the required nonlinear mapping efficiently via symmetrical double-branch gate structure and channel information sharing. Secondly, we propose spatial-shared embedding to enhance the efficiency of feature embedding for self-attention operations. It embeds patches of different sizes into a token in different self-attention heads, thereby learning multi-scale long-distance dependencies in the image and reducing the computational complexity of self-attention operations by reducing tokens. Experimental results show that with the proposed designs, our information-shared Transformer outperforms state-of-the-art SR methods in different model sizes with higher efficiency. 
>
> <p align="center">
> <img width="1333" src="figs/frame.png">
> </p>

---

## Dependencies

- Python 3.8
- PyTorch 1.8.0
- NVIDIA GPU + [CUDA](https://developer.nvidia.com/cuda-downloads)

```bash
# Clone the github repo and go to the default directory 'IST'.
git clone https://github.com/HeasonLee/IST.git
cd IST
pip install -r requirements.txt
```

## TODO

- Training on other datasets.

## Contents

1. [Datasets](#Datasets)
2. [Models](#Models)
3. [Training](#Training)
4. [Testing](#Testing)
5. [Demo](#Demo)
6. [Results](#Results)
7. [Citation](#Citation)
8. [Acknowledgements](#Acknowledgements)

---

## Datasets

Download training datasets (DIV2K + Flicr2K) and testing datasets (Set5 + Set14 + BSD100 + Urban100 + Manga109) via [Baidu Netdisk](https://pan.baidu.com/s/1moT1upzaDLQabFiXrmOBXg?pwd=dlv4) or [kaggle](https://www.kaggle.com/datasets/heasonlee/df2k-sr),  decompress them together, and replace the folder `data/` in this depository with the decompressed foder `data/`.

## Models

| Model Name     | Task                     | Scale | Trainning Dataset | Params | FLOPs  |
|:---------------|--------------------------|-------|:-----------------:|:------:|:------:|
| IST-tiny_x2    | Extremely lightweight SR | 2     |  DIV2K + Flicr2K  |  239K  | 70.7G  |
| IST-tiny_x2    | Extremely lightweight SR | 3     |  DIV2K + Flicr2K  |  247K  | 32.0G  |
| IST-tiny_x2    | Extremely lightweight SR | 4     |  DIV2K + Flicr2K  |  258K  | 19.6G  |
| IST-light*_x2  | Lightweight SR           | 2     |       DIV2K       |  581K  | 165.5G |
| IST-light\*_x3 | Lightweight SR           | 3     |       DIV2K       |  589K  | 73.7G  |
| IST-light\*_x4 | Lightweight SR           | 4     |       DIV2K       |  600K  | 44.4G  |
| IST-light_x2   | Lightweight SR           | 2     |  DIV2K + Flicr2K  |  581K  | 165.5G |
| IST-light_x3   | Lightweight SR           | 3     |  DIV2K + Flicr2K  |  589K  | 73.7G  |
| IST-light_x4   | Lightweight SR           | 4     |  DIV2K + Flicr2K  |  600K  | 44.4G  |
| IST_x2         | Classic SR               | 2     |  DIV2K + Flicr2K  | 11.58M | 2.90T  |
| IST_x3         | Classic SR               | 3     |  DIV2K + Flicr2K  | 11.61M | 1.28T  |
| IST_x4         | Classic SR               | 4     |  DIV2K + Flicr2K  | 11.64M | 0.76T  |


Download the models via [Baidu Netdisk](https://pan.baidu.com/s/1GY7nJS5LnJ3er8jzFQELjg?pwd=wnqb) or [GoogleDrive](https://drive.google.com/file/d/1lozQTKd7MUYJYrb6eDITLhjmnZzeuABN/view?usp=sharing). All visual results of IST models can be downloaded via [Baidu Netdisk](https://pan.baidu.com/s/1KaCZyencpS2UqmeovLcR3g?pwd=o2z2) or [GoogleDrive](https://drive.google.com/file/d/1kS1TEH5OSLnUQ9q6BSgVskTar3SlKo6D/view?usp=sharing).

- Cd to `code/` and use `params.py` to calculate the Params of the [models](#Models). For example:

  ```shell
  cd code
  python params.py IST-light_x2
  ```

- Cd to `code/` and use `flops.py` to calculate the FLOPs of the [models](#Models). The output image size is 1280x720 when measuring FLOPs for all the scales. For example:

  ```shell
  cd code
  python flops.py IST-light_x2
  ```

## Training

- Prepare [datasets](#Datasets) in `data/`.

- Cd to `code/` and use `train.py` to train the [models](#Models). For example:

  ```shell
  cd code
  python train.py IST-light_x2
  ```

- x2 pretrained models should be in `save\` before training x3 and x4 models.

## Testing

- Prepare [models](#Models) in `save/`.

- Cd to `code/` and use `test.py` to test the [models](#Models). For example:

  ```shell
  cd code
  python test.py IST-light_x2
  ```

## Demo

Prepare [models](#Models) in `save/`.

Prepare input images in `demo/input/`.

Cd to `code/` and use `gpu_demo.py` to do SR on GPU and CUDA. Output images will be saved in `demo/output/`. For example:

```shell
cd code
python gpu_demo.py IST-light_x2
```

Cd to `code/` and use `cpu_demo.py` to do SR on CPU. Output images will be saved in `demo/output/`. For example:

```shell
cd code
python cpu_demo.py IST-light_x2
```

## Results

Our Information-Shared Transformer (IST) outperforms state-of-the-art SR methods in 3 different model sizes, *i.e.*, IST, IST-light (\*), and IST-tiny. Detailed results can be found in the paper. All visual results of IST models can be downloaded [here](https://pan.baidu.com/s/1KaCZyencpS2UqmeovLcR3g?pwd=o2z2).

- Results of IST models in Figure 1 of the main paper. It shows the performance and model complexity comparison on Set14  benchmark for x2 super-resolution. The circle radius indicates the model size. The proposed Information-Shared Transformer (IST) models trained on DIV2K (hollow circle) and DF2K (solid circle) outperform the latest state-of-the-art SR methods, *i.e.*, SwinIR , ELAN, CAT-R, SwinIR-light, ELAN-light, SAFMN, DLGSANet and VapSR.

<p align="center">
  <img width="500" src="figs/fig1.png">
</p>

- Results of IST-tiny in Table 4 of the paper.

<p align="center">
  <img width="900" src="figs/table2.png">
</p>

- Results of IST-light and IST-light* in Table 3 of the paper.

<p align="center">
  <img width="900" src="figs/table3.png">
</p>

- Results of IST in Table 2 of the paper.

<p align="center">
  <img width="900" src="figs/table4.png">
</p>
- Visual comparison (x4) of tiny methods.

<p align="center">
  <img width="900" src="figs/resulttiny.png">
</p>

- Visual comparison (x4) of light methods.

<p align="center">
  <img width="900" src="figs/resultlight.png">
</p>

- Visual comparison (x4) of large methods.

<p align="center">
  <img width="900" src="figs/resultlarge.png">
</p>


## Citation

If you find the code helpful in your resarch or work, please cite the following paper(s).

```
@article{Li2024IST,
    title   = {Information-Shared Transformer for Efficient Image Super-Resolution},
    author  = {Li, Hesong and Fu, Ying and Zhang, Debin and Yuan, Xin and Guo, Yong and Zhang, Yulun},
    journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
    year    = {2026},
    month   = nov,
    note    = {Early Access},
    doi     = {10.1109/TPAMI.2026.3757264}
}
```

## Acknowledgements

This code is written with reference to [ELAN](https://github.com/xindongzhang/ELAN).
