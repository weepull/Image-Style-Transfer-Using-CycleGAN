# Image Style Transfer Using CycleGAN

Unpaired image-to-image translation between photographs and Monet-style paintings, built from scratch in PyTorch. Neither side needs matched before/after pairs. Published in IRJMETS, Vol. 07, Issue 05, May 2025 ([DOI](https://doi.org/10.56726/IRJMETS75399)).

| Photo (input) | Monet-style output |
|---------------|--------------------|
| <img src="samples/photo_1.jpg" width="320"> | <img src="samples/monet_1.jpg" width="320"> |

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

## Dataset

Monet2Photo from Hugging Face: about 700 Monet paintings and about 7,000 landscape photographs, unpaired. Images are resized to 256 x 256 and normalised to [-1, 1].

## Results

The model keeps the composition of the photo (horizon, river, tree line) and shifts it toward Monet's look: softer edges, blended colour and a washed, painterly sky. Fine detail such as individual trees and power lines blurs out, and outputs show some colour washout and small artefacts, which the paper also notes.

<img src="samples/training_accuracies.png" width="560">

Over 50 epochs the discriminators' accuracy climbs above 0.9 while the generators' rate of fooling them falls below 0.05. The discriminators end up dominating, a common CycleGAN failure mode and a likely cause of the blurring. That is the first thing I would fix (see below).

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
| `NoTrainIST.ipynb` | Inference only: stylises images from saved checkpoints without retraining |
| `ResearchPaper.pdf` | The published paper |

## What I'd do differently

- Rebalance training: the discriminators win too easily, so try a lower discriminator learning rate, label smoothing, or updating the generators more often
- Train longer at full spec (9 residual blocks, 200 epochs with learning-rate decay after 100, as in the original CycleGAN setup)
- Report FID so results can be compared instead of judged by eye
- Use a replay buffer of past generated images for the discriminators, as in the original CycleGAN paper, to stabilise training
- Compare against a fast neural style transfer baseline (AdaIN) and a diffusion based approach

## License

MIT
