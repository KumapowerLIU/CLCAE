<div align="center">

# CLCAE

**Delving StyleGAN Inversion for Image Editing**<br>
**A Foundation Latent Space Viewpoint** · CVPR 2023

[Hongyu Liu](https://github.com/KumapowerLIU)¹ · [Yibing Song](https://ybsong00.github.io/)² · [Qifeng Chen](https://cqf.io/)¹<br>
<sub>¹ HKUST &nbsp; ² AI³ Institute, Fudan University</sub>

[**Try CLCAE Studio**](https://huggingface.co/spaces/KumaPower/CLCAE-Studio) &nbsp; · &nbsp; [**Pretrained models**](https://huggingface.co/KumaPower/CLCAE) &nbsp; · &nbsp; [**Original 2023 code**](https://github.com/KumapowerLIU/CLCAE/tree/legacy)

[Paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Liu_Delving_StyleGAN_Inversion_for_Image_Editing_A_Foundation_Latent_Space_CVPR_2023_paper.pdf) &nbsp; · &nbsp; [Project](https://kumapowerliu.github.io/CLCAE/) &nbsp; · &nbsp; [Talk](https://www.youtube.com/watch?v=hsB9Wv50dm0) &nbsp; · &nbsp; [Quick start](#quick-start) &nbsp; · &nbsp; [Training](docs/training.md) &nbsp; · &nbsp; [Verification](docs/verification.md)

</div>

CLCAE finds an editable starting point in **W**, then predicts layer-specific refinements in **W+** and a spatial feature map **F** to recover details. This PyTorch implementation loads both original checkpoints directly. You can reconstruct an image once and explore multiple edits from the same inversion.

| Portrait · original | Inversion | Smile +2 | Age +2 |
| :---: | :---: | :---: | :---: |
| ![Aligned portrait](docs/examples/ffhq.png) | ![Reconstruction](docs/examples/ffhq-inversion.png) | ![Smile](docs/examples/smile.png) | ![Age](docs/examples/age.png) |

| Car · original | Inversion | Color −27 | Grass −18 |
| :---: | :---: | :---: | :---: |
| ![Car input](docs/examples/car.png) | ![Reconstruction](docs/examples/car-inversion.png) | ![Paint color](docs/examples/color.png) | ![Grass background](docs/examples/grass.png) |

<sub>Actual outputs of the released weights. Select the second portrait or the car in the local editor to reproduce these examples. Compare each edit with its inversion to see which details changed during reconstruction.</sub>

## Quick start

[Open the online editor](https://huggingface.co/spaces/KumaPower/CLCAE-Studio) to try both models without installing anything. The Space runs on CPU. For local use, follow the steps below.

Use Python 3.10+ with a matching PyTorch and torchvision installation. For GPU inference, install the CUDA toolkit with `nvcc` and a C++ compiler. The first CUDA call builds the StyleGAN2 extensions. The reference environment used PyTorch 2.6 and CUDA 12.4.

```bash
git clone https://github.com/KumapowerLIU/CLCAE.git
cd CLCAE
python -m pip install -e '.[demo]'
python scripts/download.py all
python app.py
```

Open the local address printed by Gradio. Choose a model, upload an image or select a sample, then click **Apply edit**. Drag and release the slider to try another strength. Each session caches one inversion. Changing the model or input clears it.

### Checkpoints

| Model | Recommended input | Native output | Hugging Face | Mirror |
| --- | --- | --- | --- | --- |
| `ffhq` | One aligned, square portrait | 1024 × 1024 | [best_model_face2.pt](https://huggingface.co/KumaPower/CLCAE/resolve/main/best_model_face2.pt) | [Google Drive](https://drive.google.com/file/d/1gCsF8mHxjhExswCchz7UpXfe-NvAhIm9/view?usp=sharing) |
| `car` | A 4∶3 photo of the full car | 512 × 384 | [best_model_car.pt](https://huggingface.co/KumaPower/CLCAE/resolve/main/best_model_car.pt) | [Google Drive](https://drive.google.com/file/d/1pd8M8CZoZWx_YkJzXTSJsCk-J41dtGmt/view?usp=sharing) |

Use `python scripts/download.py ffhq` or `python scripts/download.py car` for one domain. Add `--source drive` to use the original Google Drive mirror. For manual installation, save the files in `weights/` and run `python scripts/download.py all --verify-only` to check SHA-256. Set `CLCAE_WEIGHTS` to point the editor and CLI to another directory. The means, directions and PCA bases are [included](clcae/assets).

### Command line

```bash
# Compare W, W+ and the complete reconstruction
clcae invert --domain ffhq --input docs/examples/ffhq.png --branches --output outputs/portrait

# Render three edits with the same source
clcae edit --domain ffhq --input docs/examples/ffhq.png --attribute smile \
  --factor -2 1 2 --output outputs/smile

# Use the original car color target
clcae edit --domain car --input docs/examples/car.png --attribute color --output outputs/car
```

Each command writes `inversion.png` alongside the requested PNGs. Pass a directory to process an image tree, `--checkpoint` to specify a file, or `--resize` for a 256-pixel-wide evaluation image. The CLI also works as `python -m clcae`.

### Python

```python
from clcae import CLCAE

model = CLCAE.from_pretrained("ffhq")
source = model.invert("docs/examples/ffhq.png")
model.reconstruct(source).save("inversion.png")
model.edit(source, "smile", factor=2).save("smile.png")
model.edit(source, "age", factor=-2).save("age.png")
```

## Editing controls

| Domain | Method | Directions | Meaning of `factor` |
| --- | --- | --- | --- |
| Portrait | InterFaceGAN · W | `age`, `smile`, `pose` | Relative displacement. Try −2 to +2. |
| Portrait | GANSpace · W+ | `eyes`, `beard`, `lip`, `white_hair` | Absolute target on a PCA axis |
| Car | GANSpace · W+ | `viewpoint1`, `viewpoint2`, `cube`, `color`, `grass` | Absolute target on a PCA axis |

InterFaceGAN shifts the shared W code before predicting W+ and F again. GANSpace changes selected W+ layers. **Zero is neutral only for a relative displacement.** For a GANSpace edit, omit the factor to use its [preset target](clcae/editing/directions.py). Both paths transfer the change in decoder features at layer 5 and keep synthesis noise fixed.

## How it works

<img src="doc/pipeline.png" alt="CLCAE inversion from the input image to W, W+ and feature refinement" width="100%">

**Stage 1** aligns generated images with their known W codes using contrastive learning. **Stage 2** freezes the embedding networks and generator, then trains the inversion encoder with supervision on three reconstructions. See the [training guide](docs/training.md) for data, losses, initialization and restarts.

<details>
<summary>Contrastive learning and examples from the paper</summary>

![Image and latent encoders in stage one](doc/contrastive.png)
![Portrait and car edits from the original paper](doc/teaser.png)

</details>

## Compatibility

The [verification report](docs/verification.md) compares the current implementation with [the original source](https://github.com/KumapowerLIU/CLCAE/tree/55986ea75577a48a50e5f57302009dafbc0d8919) using the same two checkpoints, inputs, means and noise settings. It includes the car mean reconstruction procedure, native crop convention and the [per-output errors](docs/release.json).

## Citation

```bibtex
@InProceedings{Liu_2023_CVPR,
  author    = {Liu, Hongyu and Song, Yibing and Chen, Qifeng},
  title     = {Delving StyleGAN Inversion for Image Editing: A Foundation Latent Space Viewpoint},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2023},
  pages     = {10072--10082}
}
```

Thanks to [pSp](https://github.com/eladrich/pixel2style2pixel), [e4e](https://github.com/omertov/encoder4editing), [FeatureStyleEncoder](https://github.com/InterDigitalInc/FeatureStyleEncoder) and [StyleGAN2-PyTorch](https://github.com/rosinality/stylegan2-pytorch). The [car PCA basis](https://github.com/omertov/encoder4editing/blob/99ea50578695d2e8a1cf7259d8ee89b23eea942b/editings/ganspace_pca/cars_pca.pt) comes from e4e. See the [CLCAE license](LICENSE) and the notices in individual files for third-party components.
