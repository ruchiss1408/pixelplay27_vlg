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
- Validation score: 0.8589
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

## Experiment 4: Pretrained ResNet18 encoder

Same U-Net decoder and L1+SSIM loss as Experiment 3, but replaced the hand-built encoder
with a pretrained ResNet18 backbone (ImageNet weights) via torchvision. The idea: instead
of learning what edges/textures look like from scratch using only our 3600 training tiles,
start from a network that already knows this from millions of real-world photos, and
fine-tune it for restoration.

Required a new `FlexUp` decoder block instead of the original `Up` class, since ResNet18's
channel counts (64 → 64 → 128 → 256) don't follow the simple doubling pattern the
hand-built encoder used — the original `Up` class crashed with a channel-mismatch error
when concatenating skip connections.

- Validation score: **0.8842**
- Leaderboard score: **0.78949** (new best, up from 0.77002)

Notebook: [experiment4_resnet_encoder.ipynb](./experiment4_resnet_encoder.ipynb)
**Note:** Since all experiments were built on one shared/reused Kaggle notebook, 
each notebook file here is a snapshot of that notebook at the time it was 
downloaded, and may include cells for other experiments too. The relevant 
section for each experiment is clearly labeled within the notebook 
(look for the markdown/comment headers, e.g. "Experiment 4: ResNet18 encoder").

## Experiment 5: ResNet18 encoder + data augmentation

Same architecture and loss as Experiment 4, but added random horizontal/vertical flip
augmentation to the training batches. The idea: validation score (0.8842) was noticeably
higher than the leaderboard score (0.78949), suggesting some overfitting to the exact
3600 training tiles — augmentation increases effective data variety without needing new
images.

- Validation score: **0.8878**
- Leaderboard score: **0.79177** (new best, up from 0.78949)

Note: this run trained for 40 epochs total (the training cell was re-run once), not a
clean 20-epoch comparison against Experiment 4 — so some of the gain may be from extra
training time rather than augmentation alone. Flagging this honestly rather than
overclaiming the effect of augmentation by itself.

Notebook: [experiment5_resnet_augmentation.ipynb](./experiment5_resnet_augmentation.ipynb)

**Current best result: 0.80275** (Experiment 5: U-Net + ResNet18 encoder + L1/SSIM loss + flip augmentation + 8-way dihedral test-time augmentation at inference)

## Experiment 6: Deeper pretrained encoder (ResNet34) — a negative result

Same recipe as Experiment 5 (augmentation, L1+SSIM loss), but swapped ResNet18 for the
deeper ResNet34 backbone, trained cleanly for 25 epochs (no accidental extra training
this time). Hypothesis: more capacity in the encoder should capture more detail.

- Validation score: **0.8860** — slightly *lower* than Experiment 5's 0.8878

Result: bigger didn't help. With only 3600 training tiles, ResNet34's extra depth likely
doesn't have enough data to make good use of its larger capacity, and may be marginally
overfitting compared to ResNet18. This was a useful negative result — not every "more
powerful" change actually improves performance, and testing that assumption mattered more
than assuming it. Not submitted to the leaderboard since it didn't beat the existing best.

Notebook: [experiment6_resnet34_backbone.ipynb](./experiment6_resnet34_backbone.ipynb)

## Further attempts (Experiments 7–9)

Several additional techniques were tried after Experiment 5 in search of a further
improvement:

- **Experiment 7** — learning-rate decay (cosine schedule) + test-time augmentation (TTA).
  Validation score: 0.8761
- **Experiment 8** — ensembling the ResNet18 and ResNet34 models' predictions together
- **Experiment 9** — AdamW optimizer + StepLR schedule + dropout in the decoder (to fight
  overfitting directly). Validation score: 0.8747

None beat Experiment 5's 0.8878 validation / 0.79177 leaderboard score, so none were
submitted. This suggests Experiment 5's combination (pretrained ResNet18 + L1/SSIM loss +
simple flip augmentation) is a genuine sweet spot for this amount of training data — added
complexity didn't pay off without more data to justify it.

## Final result

**Current best result: 0.80275** (Experiment 5: U-Net + ResNet18 encoder + L1/SSIM loss + flip augmentation + 8-way dihedral test-time augmentation at inference)
