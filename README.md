# pixelplay27_vlg
VLG Pixel Play'27 hackathon — satellite image restoration

## Approach & Results

### Experiment 1: Baseline CNN
- Simple 2-layer CNN (pool→conv→conv→upsample)
- Validation score: 0.4475
- Leaderboard score: 0.44693

### Experiment 2: U-Net from scratch
- Encoder-decoder with skip connections, BatchNorm, MSE loss
- 482,067 parameters
- Validation score: 0.8613
- Leaderboard score: 0.75227
- Why it works better: skip connections preserve fine spatial detail 
  (edges, textures) that the baseline's aggressive pooling destroys.

### Key learnings
- Learning rate needed lowering (0.01 → 0.0005) for the deeper model
- BatchNorm was essential to prevent vanishing gradients during training
