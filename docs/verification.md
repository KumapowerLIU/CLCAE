# Checkpoint compatibility

[Back to CLCAE](../README.md) · [Raw comparisons](release.json) · [Test runner](../tests/compare_release.py) · [Original source](https://github.com/KumapowerLIU/CLCAE/tree/55986ea75577a48a50e5f57302009dafbc0d8919)

We loaded the same released state dictionaries into the original and refactored models, then ran both on one **NVIDIA H100 80 GB** in deterministic FP32. The environment used PyTorch 2.6.0, CUDA 12.4, batch size 1, fixed synthesis noise for editing and TF32 disabled. The test compares floating-point RGB tensors before clipping or PNG conversion and requires exact equality.

| Checkpoint | Strictly loaded entries | Inputs | Reconstructions | Edits | Max absolute difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| FFHQ | 1,062 | 6 | 18 | 132 | 0 |
| Car | 988 | 6 | 18 | 60 | 0 |

Each input has a W reconstruction, a W+ reconstruction and a feature-refined inversion. The portraits are the six panels of [the original input sheet](encoding_inputs.jpg). The [car input manifest](car-inputs.json) identifies the HyperStyle, ReStyle, e4e and Stanford Cars examples. Checkpoint and input hashes are in the [JSON report](release.json).

- Portraits cover age, smile and pose at ±1, ±2 and ±3. Eyes, beard and lip use the original GANSpace script. The white hair tuple appears in the original code behind an unreachable selector, so we passed it directly to the same reference renderer.
- Cars cover both viewpoint targets, color, shape and grass. Each target is tested at its preset value and halfway from the current PCA coordinate.
- The local editor check separately compares the CLI and Gradio callbacks for portrait smile +2 and car color −27. It also exercises the cached inversion and all 12 controls.

### Reproducing the inputs and crop

The FFHQ mean image and W mean come from the [authors’ FFHQ assets](https://drive.google.com/drive/folders/19Q75nlaZ8KVdUd6C9s2y6c1cKXuB90TS?usp=sharing). The private car mean PNG was unavailable. We used the W mean from the [car StyleGAN2 weights](https://drive.google.com/file/d/1JzUJlBs_lRpOAU0gxDsftv4YQ1gqxXmg/view?usp=sharing). All 153 generator entries matched the car decoder. We rendered the mean with fixed noise at 512 × 512, rounded to 8-bit RGB and used the resulting PNG for **both** implementations. The [bundled car PCA](../clcae/assets/car/cars_pca.pt) comes from [e4e](https://github.com/omertov/encoder4editing/blob/99ea50578695d2e8a1cf7259d8ee89b23eea942b/editings/ganspace_pca/cars_pca.pt).

The old car evaluation crop uses rows `32:224` after pooling to 256 × 256. Native renders require the equivalent `64:448` crop at 512 × 512. We compared the original renderer and the new one at that same native 4∶3 crop. This intentionally avoids the old script’s fixed 192-row slice on a native 512-pixel image.

The optional `previews` entries compare with 192 previously saved 8-bit PNGs from a separate run. Those differ by at most one code value per channel. The exact FP32 result above applies to the paired run under identical settings. The checks measure implementation compatibility. Editing quality and agreement with a missing private asset remain separate questions.

### What was checked for training

For each of the 12 inputs we compared the seven tensors used in the inversion objective at feature scales 0, 0.5 and 1. With matched random seeds, all **252 tensors** matched exactly. These checks use evaluation mode with randomized synthesis noise and gradients disabled.

The [loss tests](../tests/test_losses.py) separately compare the original scalar objective and gradients on synthetic inputs, with lightweight substitutes for external feature extractors. The [data](../tests/test_data.py), [model](../tests/test_model.py) and [trainer](../tests/test_training.py) tests cover preprocessing, branch shapes, loss inputs and restart bookkeeping. Neither public model was updated. Historical data ordering, distributed topology and complete optimizer states are unavailable, so a training trajectory cannot be inferred from these tests.

## Run the checks

Install the extra dependencies used by the original checkout. Export a clean copy of the original code beside the repository.

```bash
python -m pip install -e '.[demo,test]' timm tqdm matplotlib
mkdir -p ../clcae-reference
git archive 55986ea75577a48a50e5f57302009dafbc0d8919 | tar -x -C ../clcae-reference
CLCAE_REFERENCE=../clcae-reference python -m pytest -q -m 'not gpu'
```

With the two checkpoints in `weights/` and a CUDA build environment, check both front ends. The final command accepts directories of your own aligned portraits and car images. The example below uses the two README inputs.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
CLCAE_TEST_EDITOR=1 python -m pytest -q tests/test_editor.py

mkdir -p outputs/check/faces outputs/check/cars
cp docs/examples/ffhq.png outputs/check/faces/
cp docs/examples/car.png outputs/check/cars/
python tests/compare_release.py --reference ../clcae-reference --weights weights \
  --faces outputs/check/faces --cars outputs/check/cars --report outputs/check/report.json
```

The comparison stops on any mismatch. Match software, hardware and precision settings when comparing against saved images across runs.
