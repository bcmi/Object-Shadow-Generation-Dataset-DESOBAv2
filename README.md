# Real-world Shadow Generation Dataset DESOBAv2 and the Official Implementation of SGDiffusion

This is the official repository for the following paper:

> **Shadow Generation for Composite Image Using Diffusion Model**  [[arXiv]](https://arxiv.org/pdf/2403.15234.pdf)<br>
>
> Qingyang Liu, Junqi You, Jianting Wang, Xinhao Tao, Bo Zhang, Li Niu<br>
> Accepted by **CVPR 2024**.

Our improved version GPSDiffusion can be found [here](https://github.com/bcmi/GPSDiffusion-Object-Shadow-Generation).

## Demo
Try this [online demo](http://libcom.ustcnewly.com/) for image composition (object insertion) built upon [libcom](https://github.com/bcmi/libcom) toolbox and have fun!

[![]](https://github.com/user-attachments/assets/87416ec5-2461-42cb-9f2d-5030b1e1b5ec)


## Dataset


**DESOBAv2** is a large-scale real-world shadow generation dataset containing object-shadow pairs like [**DESOBA**](https://github.com/bcmi/Object-Shadow-Generation-Dataset-DESOBA) dataset with 28,573 foreground objects, which is useful for supervised shadow generation methods. It has 21,575 real images with 28,573 object-shadow pairs from outdoor scenes. In the following example images, from left to right, we show the composite image, the foreground object mask, the foreground shadow mask, the background object mask, the background shadow mask, the ground-truth target image.  

 
<img src='examples/example_dataset.jpg' align="center" width=70%>

We provide two versions: the full-resolution version and the 512-resolution version. The full-resolution version is available on: [[Baidu_Cloud]](https://pan.baidu.com/s/1DyZ2dXKwColI1uCxErKgiw?pwd=7avb) (access code:  7avb) or [[Dropbox]](https://www.dropbox.com/scl/fi/k6k1j0g8cf4e19mb4hra7/DESOBAv2.zip?rlkey=vryqsnm89ot5cmgnpmwznc0zg&st=1wqgt6q5&dl=0). The 512-resolution version is available on: [[Baidu_Cloud]](https://pan.baidu.com/s/1jV-E2MNg0Qt7zQJdrCpQSQ?pwd=dx3k) (access code: dx3k) or [[Dropbox]](https://www.dropbox.com/scl/fi/h69omehafcdxgcrnb465n/DESOBAv2_512.zip?rlkey=b6ul5ok8a820xyemvyh13gmfc&st=s5tl2ek3&dl=0). We also provide the training-test split. Each version has the following file structure:

```
  ├── background_object_masks:
       ├── 1_0.jpg
       ├── 1_1.jpg
       ├── ……
  ├── background_shadow_masks:
       ├── 1_0.jpg
       ├── 1_1.jpg
       ├── ……
  ├── object_masks:
       ├── 1_0.jpg
       ├── 1_1.jpg
       ├── ……
  ├── shadow_masks:
       ├── 1_0.jpg
       ├── 1_1.jpg
       ├── ……
  ├── shadowfree_imgs
       ├── 1_0.jpg
       ├── 1_1.jpg
       ├── ……
  ├── shadow_imgs:
       ├── 1_0.jpg
       ├── 1_1.jpg
       ├── ……
  ├── TrainLabel.txt
  └── TestLabel.txt
  ```

Note that the image quality of shadow_imgs and shadowfree_imgs is compromised due to the side effect of image inpainting methods used at that time. Besides, the original shadow images are unfortunately lost. To compensate such loss, we rely on GPT-Image-2 to restore 21,569 shadow_imgs  [[Baidu_Cloud]](https://pan.baidu.com/s/1g5NRBJAHbG7kRpe8p6LNcw?pwd=i73h) or [[Dropbox]](https://www.dropbox.com/scl/fi/pvdz5r41px7b5s21tt1xe/shadow_imgs_restored.zip?rlkey=v8k9zw95a9f0j23v7lhj0mrqk&st=m4zntmf5&dl=0) to facilitate future shadow research in need of high-quality shadow images. 

We also release 22,469 unused shadow images  [[Baidu_Cloud]](https://pan.baidu.com/s/1utQKoxfHxsPMWJuVDcMZEw?pwd=gtgr) or
 [[Dropbox]](https://www.dropbox.com/scl/fi/2owfc5ldmc4jagjl2x4dl/unused_images.rar?rlkey=gviewtvfktyc1y00d0fv7inx8&st=wvdriebx&dl=0), in case that you want to extend DESOBAv2 dataset. 

## Our SGDiffusion
Here we provide PyTorch implementation and the trained model of our SGDiffusion.

### Installation
- Clone this repo:
    git clone https://github.com/bcmi/Object-Shadow-Generation-Dataset-DESOBAv2.git
- Download the DESOBAv2 dataset. Unzip `desobav2-256x256.rar` or `desobav2-full-resolution-version.rar` to `./data/`, and rename it to `desobav2`.
- Download the checkpoints from [[Baidu Cloud]](https://pan.baidu.com/s/11tr_H9YYIM7UzwOtbHzmpQ?pwd=bcmi) (access code: bcmi) or [[Dropbox]](https://www.dropbox.com/scl/fo/y345ctv86zdyamwxv4i4h/AGUqbGKxhD-ipBssbgXKrFw?rlkey=j7hieqaexadn18rbajkbzloj4&st=9xyk2yfa&dl=0). Unzip `ckpt.rar` to `./data/`. Note that we also provide an alternative model
`DESOBAv2_2.pth`, which can replace `DESOBAv2.pth` in `ckpt.rar`.

### Environment
    conda env create -f environment.yaml
    conda activate SGDiffusion

### Training
    python train_SGDiffusion.py

### Inference
    python infer_SGDiffusion.py

### Post-processing
    python post_processing.py

### Evaluation
    python eval_result.py
    
## Other Resources

+ [Awesome-Object-Shadow-Generation](https://github.com/bcmi/Awesome-Object-Shadow-Generation)
+ [Awesome-Image-Composition](https://github.com/bcmi/Awesome-Object-Insertion)
