# SCHAN: Spatial-Channel Hybrid Attention Network for Single Image Super-Resolution

Hesong Li, [Ying Fu](https://ying-fu.github.io/), [Yulun Zhang](http://yulunzhang.com/), and Debing Zhang, "SCHAN: Spatial-Channel Hybrid Attention Network for Single Image Super-Resolution", 2023

[paper] [arXiv] [supplementary material] [[visual results]()] [[pretrained models]()]

---

> **Abstract:** *Single image super-resolution (SR) aims to reconstruct a high-resolution image from a low-resolution image. Transformer-based SR methods have been proven to be effective in exploring feature self-similarity and have become state-of-the-art SR methods. However, the single embedding method and the simple gap blocks in previous Transformers make the attention maps and the features in different heads and adjacent blocks tend to be similar. It limits Transformers to extract and enhance different types of features. In this paper, we propose Spatial-Channel Hybrid Embedding (SCHE) to make different self-attention heads focus on self-similarity information with different window and patch sizes, and reduce the computational cost of self-attention operations. We also present an efficient convolutional module named Spatial-Channel Hybrid Gate (SCHG). It is inserted before each self-attention operation to play appropriate nonlinear feature conversion and provide more effective input feature maps for the self-attention operations. With the proposed SCHE and SCHG, our Spatial-Channel Hybrid Attention Network (SCHAN) is more effective in feature extraction and outperforms state-of-the-art SR methods in different model sizes.*
>
> <p align="center">
> <img width="1000" src="figs/frame.png">
> </p>

---

## Dependencies

- Python 3.8
- PyTorch 1.8.0
- NVIDIA GPU + [CUDA](https://developer.nvidia.com/cuda-downloads)

```bash
# Clone the github repo and go to the default directory 'SCHAN'.
git clone https://github.com/HeasonLee/SCHAN.git
cd SCHAN
pip install -r requirements.txt
```

## TODO

- Training on other datasets.

## Contents

1. [Datasets](#Datasets)
1. [Models](#Models)
1. [Training](#Training)
1. [Testing](#Testing)
1. [Demo](#Demo)
1. [Results](#Results)
1. [Citation](#Citation)
1. [Acknowledgements](#Acknowledgements)

---

## Datasets

Download training datasets (DIV2K + Flicr2K) and testing datasets (Set5 + Set14 + BSD100 + Urban100 + Manga109) [here](https://pan.baidu.com/s/1moT1upzaDLQabFiXrmOBXg?pwd=dlv4),  decompress them together, and replace the folder `data/` in this depository with the decompressed foder `data/`.

## Models

| Model Name      | Task                     | Scale | Trainning Dataset | Params | FLOPs  |
| :-------------- | ------------------------ | ----- | :---------------: | :----: | :----: |
| SCHAN_x2        | Classic SR               | 2     |  DIV2K + Flicr2K  | 11.58M | 2.90T  |
| SCHAN_x3        | Classic SR               | 3     |  DIV2K + Flicr2K  | 11.61M | 1.28T  |
| SCHAN_x4        | Classic SR               | 4     |  DIV2K + Flicr2K  | 11.64M | 0.76T  |
| SCHAN-light_x2  | Lightweight SR           | 2     |       DIV2K       |  581K  | 165.5G |
| SCHAN-light_x3  | Lightweight SR           | 3     |       DIV2K       |  589K  | 73.7G  |
| SCHAN-light_x4  | Lightweight SR           | 4     |       DIV2K       |  600K  | 44.4G  |
| SCHAN-light+_x2 | Lightweight SR           | 2     |  DIV2K + Flicr2K  |  581K  | 165.5G |
| SCHAN-light+_x3 | Lightweight SR           | 3     |  DIV2K + Flicr2K  |  589K  | 73.7G  |
| SCHAN-light+_x4 | Lightweight SR           | 4     |  DIV2K + Flicr2K  |  600K  | 44.4G  |
| SCHAN-tiny_x2   | Extremely lightweight SR | 2     |  DIV2K + Flicr2K  |  239K  | 70.7G  |
| SCHAN-tiny_x2   | Extremely lightweight SR | 3     |  DIV2K + Flicr2K  |  247K  | 32.0G  |
| SCHAN-tiny_x2   | Extremely lightweight SR | 4     |  DIV2K + Flicr2K  |  258K  | 19.6G  |

Download the models [here](https://pan.baidu.com/s/1GY7nJS5LnJ3er8jzFQELjg?pwd=wnqb). All visual results of SCHAN models can be downloaded [here](https://pan.baidu.com/s/1KaCZyencpS2UqmeovLcR3g?pwd=o2z2).

- Cd to `code/` and use `params.py` to calculate the Params of the [models](#Models). For example:

  ```shell
  cd code
  python params.py SCHAN-light+_x2
  ```

- Cd to `code/` and use `flops.py` to calculate the FLOPs of the [models](#Models). The output image size is 1280x720 when measuring FLOPs for all the scales. For example:

  ```shell
  cd code
  python flops.py SCHAN-light+_x2
  ```

## Training

- Prepare [datasets](#Datasets) in `data/`.

- Cd to `code/` and use `train.py` to train the [models](#Models). For example:

  ```shell
  cd code
  python train.py SCHAN-light+_x2
  ```

- x2 pretrained models should be in `save\` before training x3 and x4 models.

## Testing

- Prepare [models](#Models) in `save/`.

- Cd to `code/` and use `test.py` to test the [models](#Models). For example:

  ```shell
  cd code
  python test.py SCHAN-light+_x2
  ```

## Demo

Prepare [models](#Models) in `save/`.

Prepare input images in `demo/input/`.

Cd to `code/` and use `gpu_demo.py` to do SR on GPU and CUDA. Output images will be saved in `demo/output/`. For example:

```shell
cd code
python gpu_demo.py SCHAN-light+_x2
```

Cd to `code/` and use `cpu_demo.py` to do SR on CPU. Output images will be saved in `demo/output/`. For example:

```shell
cd code
python cpu_demo.py SCHAN-light+_x2
```

## Results

Our Spatial-Channel Hybrid Attention Network (SCHAN) outperforms state-of-the-art SR methods in 3 different model sizes, *i.e.*, SCHAN, SCHAN-light (+), and SCHAN-tiny. Detailed results can be found in the paper. All visual results of SCHAN models can be downloaded [here](https://pan.baidu.com/s/1KaCZyencpS2UqmeovLcR3g?pwd=o2z2).

- Results of SCHAN models in Figure 1 of the main paper. It shows the performance and model complexity comparison on Set14  benchmark for x2 super-resolution. The circle radius indicates the model size. The proposed Spatial-Channel Hybrid Attention Network (SCHAN) models trained on DIV2K (hollow circle) and DF2K (solid circle) outperform the latest state-of-the-art SR methods, *i.e.*, SwinIR , ELAN, CAT-R, SwinIR-light, ELAN-light, and VapSR.

<p align="center">
  <img width="500" src="figs/fig1.jpg">
</p>

- Results of SCHAN in Table 2 of the main paper.

<p align="center">
  <img width="900" src="figs/tab2.jpg">
</p>

- Results of SCHAN-light and SCHAN-light+ in Table 3 of the main paper.

<p align="center">
  <img width="900" src="figs/tab3.jpg">
</p>


- Results of SCHAN-tiny in Table 4 of the main paper.

<p align="center">
  <img width="900" src="figs/tab4.jpg">
</p>


- Visual comparison (x4) in the main paper.

<p align="center">
  <img width="900" src="figs/fig3.jpg">
</p>


- Visual comparison (x4) in the supplementary material.

<p align="center">
  <img width="900" src="figs/suppfig1.jpg">
  <img width="900" src="figs/suppfig2.jpg">
</p>

## Citation

If you find the code helpful in your resarch or work, please cite the following paper(s).

```
@inproceedings{Li2023SCHAN,
    title={SCHAN: Spatial-Channel Hybrid Attention Network for Single Image Super-Resolution},
    author={Li, Hesong and Fu, Ying and Zhang, Yulun and Zhang, Debing},
    booktitle={XXX},
    year={2023}
}
```

## Acknowledgements

This code is written with reference to [ELAN](https://github.com/xindongzhang/ELAN).
