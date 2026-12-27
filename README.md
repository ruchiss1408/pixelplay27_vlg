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

### Experiment 3: U-Net with L1 + SSIM loss
- Same U-Net architecture as Experiment 2 — only the loss function changed
- Loss: `0.7 × L1 + 0.3 × (1 - SSIM)` instead of plain MSE
- Rationale: SSIM is part of the actual competition scoring metric, so training 
  with a loss closer to it should better match how submissions are graded
- Validation score: 0.8744 (up from 0.8613 with MSE)
- Leaderboard score: 0.77002 (up from 0.75227 with MSE)
- Takeaway: the hypothesis held — matching the loss function to the real 
  eval metric gave a real, consistent improvement on both validation and leaderboard
- Notebook: [`experiment3_l1_ssim_notebook.ipynb`](experiment3_l1_ssim_notebook.ipynb)

## Current best result
U-Net with L1+SSIM loss — **0.77002** on the public leaderboard
