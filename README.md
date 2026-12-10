# Image Style Transfer Using CycleGAN

Unpaired image-to-image translation between photographs and Monet-style paintings, built from scratch in PyTorch. Neither side needs matched before/after pairs. Published in IRJMETS, Vol. 07, Issue 05, May 2025 ([DOI](https://doi.org/10.56726/IRJMETS75399)).

<!-- TODO: add 3 or 4 results as a grid: photo | Monet-style output. Take them from ResearchPaper.pdf or re-run the last cell of the notebook. -->
| Photo | Monet-style output |
|-------|--------------------|
| ![](samples/photo_1.jpg) | ![](samples/monet_1.jpg) |
| ![](samples/photo_2.jpg) | ![](samples/monet_2.jpg) |

## How it works

CycleGAN trains two generators and two discriminators together:

- **G_XtoY** turns photos into paintings and **G_YtoX** turns paintings into photos
- **D_X** and **D_Y** learn to tell real images in each domain from generated ones
- **Cycle consistency** forces G_YtoX(G_XtoY(x)) ≈ x, so the content of the photo survives the style change without paired data
- **Identity loss** discourages the generators from changing colours when an image is already in the target domain

## Architecture

| Part | Design | Parameters |
|------|--------|-----------|
| Generator (x2) | 3 strided conv encoder layers, 6 residual blocks at 256 channels, 3 transposed conv decoder layers, instance norm, tanh output | 8.39M each |
| Discriminator (x2) | 4x4 strided convs with instance norm and LeakyReLU(0.2), producing a 15x15 patch map of real/fake scores | 2.76M each |

Weights are initialised from N(0, 0.02).

## Training

| Setting | Value |
|---------|-------|
| Framework | PyTorch |
| Image size | 256 x 256, normalised to [-1, 1] |
| Adversarial loss | Least squares (LSGAN), weight 0.5 |
| Cycle consistency loss | L1, λ = 10 |
| Identity loss | L1, λ = 5 |
| Optimiser | Adam, lr 2e-4, betas (0.5, 0.999) |
| Batch size | 16 |
| Epochs | 50 |
| Seed | 42 |

<!-- TODO: dataset. How many Monet paintings and how many photos, and where they came from (e.g. a Kaggle dataset). -->

## Results

<!-- TODO: one honest paragraph. What the outputs look like, where it works (landscapes? skies?), where it fails (faces? fine detail? colour shifts?). -->

## Run it

```bash
git clone https://github.com/weepull/Image-Style-Transfer-Using-CycleGAN
cd Image-Style-Transfer-Using-CycleGAN
pip install -r requirements.txt
jupyter notebook ImageStyleTransfer_Final.ipynb
```

Or open the notebook in Google Colab with a GPU runtime. Set `path_monet` and `path_photo` in the third cell to your two image folders.

| File | What it is |
|------|-----------|
| `ImageStyleTransfer_Final.ipynb` | Full pipeline: data loading, models, training, sampling, exporting stylised images |
| `NoTrainIST.ipynb` | <!-- TODO: one line on what this one does --> |
| `ResearchPaper.pdf` | The published paper |

## What I'd do differently

- Add a quantitative metric such as FID, so results can be compared instead of judged by eye
- Use a replay buffer of past generated images for the discriminators, as in the original CycleGAN paper, to stabilise training
- Compare against a fast neural style transfer baseline (AdaIN) and a diffusion based approach

## License

MIT
