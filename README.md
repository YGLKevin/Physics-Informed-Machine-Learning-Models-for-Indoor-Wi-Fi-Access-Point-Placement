# Physics-Informed Machine Learning Models for Indoor Wi-Fi Access Point Placement

**University of Toronto · IEEE AP-S/URSI 2021**

[IEEE Xplore](https://ieeexplore.ieee.org/document/9704654) · [Paper (PDF)](./Physics-Informed%20Machine%20Learning%20Models%20for%20Indoor%20Wi-Fi%20Access%20Point%20Placement%20Final%20Version.pdf) · [Conference slides](./IEEE%20Conference%20Presentation.pdf) · [PyTorch implementation](./dcgan_v8_final.py)

How does Wi-Fi coverage change when you move an access point? We trained a neural network to predict a map of received signal strength (RSS) for each candidate location on a fixed floor plan.

In our benchmark, the trained model generated a coverage map in **0.42 seconds** on average, compared with **43.03 seconds** for ray tracing. A network planner could use the model to screen many locations and reserve detailed simulations for the most promising ones.

## How it works

1. **Simulate coverage.** A ray-tracing simulator models how radio waves travel through the building. Its output provides the reference maps the network learns from.
2. **Encode the location.** The input combines a 36 × 36 RGB image with a binary mask marking the access point. The mask gives the network a fourth input channel.
3. **Predict the map.** A six-level U-Net generator predicts the signal map. During training, a convolutional discriminator learns to distinguish generated maps from simulated ones. Together they form a modified deep convolutional generative adversarial network (DCGAN).

**My contribution.** I implemented the four-layer convolutional discriminator and the adversarial training framework in PyTorch.

## Results

We split 1,296 simulated maps into training, validation, and test sets in an 80/10/10 ratio.

| Metric | Result |
| --- | ---: |
| Training pixel-wise accuracy | 79.00% |
| Validation pixel-wise accuracy | 78.84% |
| Test pixel-wise accuracy | **78.02%** |
| Average runtime reduction vs. ray tracing | **99.02%** |

**Reading the score.** We scale RGB values to the range 0–1, then subtract the mean absolute error from one. A perfect match scores 100%. Because the score averages over the whole map, it can hide a local error such as a missed dead zone in a meeting room.

**Scope.** We tested new access point locations within one building layout. Performance on other layouts remains untested.

## Exploring the project

- **Visual comparison.** Figures 3–6 on page 2 of the paper show the input location, prediction, reference map, and coverage overlaid on the floor plan.
- **Source code.** In [`dcgan_v8_final.py`](./dcgan_v8_final.py), start with `creating_input_with_mask`, `UNetGenerator`, and `Discriminator`. The functions `train_dcgan` and `pixel_accuracy` cover training and evaluation.
- **Reproducing the experiment.** The Google Colab export uses project-specific Drive paths. Retraining requires the coordinate lookup CSV, the simulated map images, and updated file paths. The repository does not include the dataset or trained weights.
