# Person masking for visual mapping and navigation

[한국어](../README.md) · [Hallway video](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/mask-comparison.mp4) · [First-person RGB point clouds](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-comparison.mp4) · [Per-frame measurements](../data/frames.csv)

A person walking down a hallway should stay visible to a moving robot without becoming a permanent wall in its map. This experiment separates the static reconstruction path from the local obstacle path using **348 frames of a recorded monocular hallway clip** at 5 Hz.

### Original hallway comparison · December 7

[![Side-by-side hallway replay with person masks on the right](../assets/preview.gif)](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/mask-comparison.mp4)

[Download the full 69.6-second recording at 5 fps](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/mask-comparison.mp4). Watch 00:46–00:52. Teal dots show a subset of valid depth samples. The right-hand panel highlights the detected person in pink and excludes those samples.

### First-person RGB point clouds · December 9

[![The same hallway viewed with and without person masking at 47 seconds](../assets/pointcloud-preview.png)](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-comparison.mp4)

[Download the full 69.6-second comparison at 15 fps](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-comparison.mp4). Compare the person's silhouette on the left with the same part of the corridor on the right at 00:47. Both MP4s are unchanged experiment exports. Only the README previews were extracted from them.

## Static reconstruction

1. [PeopleSemSegNet ShuffleSeg](../pipeline/hallway-person-mask/segment.py) detected the person class in 205 frames. An elliptical 9×9 dilation protects the boundary.
2. The [LingBot-Map adapter](../pipeline/hallway-person-mask/reconstruct.py) replaces every overlapping 14×14 DINOv2 patch with a mask token. It also zeros predicted depth and confidence inside the padded mask before window alignment. The windowed path calls `forward` directly, so a standard output hook missed this step in the initial implementation.
3. [nvblox fusion](../pipeline/hallway-person-mask/fuse.py) excludes masked geometry and color. Missing depth represents an unobserved region. It does not establish that the space is traversable.

| Measurement | Baseline | Masked |
|---|---:|---:|
| Valid depth samples inside the padded mask | 342,762 | **0** |
| Valid depth samples across all frames | 21,684,242 | 21,168,744 |
| Masked patches, deduplicated across windows | 0 | 10,596 |

Zero retained samples verifies exclusion within the detected mask. It does not measure segmentation recall. After similarity alignment, the median camera position difference was 0.293% of the baseline trajectory bounding-box diagonal. There was no ground-truth trajectory.

## Local obstacles

At 50 seconds, 377 projected person points fell into 28 grid cells. Nav2 marked 16 of these cells with masked depth and all 28 with person depth retained. A separate controlled ray test cleared an old obstacle from cost 100 to 0. The static map file remained unchanged during replay.

These are recorded, relative-scale tests with ROS 2 Humble and the Nav2 ObstacleLayer. Live navigation, metric accuracy and collision avoidance were outside the evaluation.

## Verify the results on CPU

```bash
python -m pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests -v
```

The script recomputes counts from packed binary masks and validity maps and checks the 28 recorded cell costs. Install PyTorch to run the additional overlapping-window hook test. The repository includes [integration scripts](../pipeline/) and [experiment notes](method.md). The separate source recording, full map files and model weights are excluded.
