# Person masking for visual mapping and navigation

[한국어](../README.md) · [All recordings](https://github.com/yr99032536-hue/lingbot-person-masking/releases/tag/v1.1) · [Per-frame measurements](../data/frames.csv)

## 1. Does the pedestrian remain in the 3D map?

**Look down the center of the hallway at 00:47.** The baseline RGB point cloud on the left retains the outline of a head and torso. The masked reconstruction on the right shows the corridor floor where the person stood.

[![Two registered RGB point clouds viewed along the same camera path](../assets/pointcloud-preview.gif)](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-comparison.mp4)

[**Full RViz comparison · 69.6 s**](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-comparison.mp4) · [High-bitrate original · 234 MB](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-original.mp4) · [Still at 00:47](../assets/pointcloud-preview.png)

The [point cloud export](../data/pointcloud-summary.json) sampled every second row and column of each depth frame. Valid samples inside the padded person mask dropped from **86,095 to 0** before voxel filtering. This measures the detected region. People missed by the detector could still appear elsewhere in the map.

## 2. Fused map after masking

[![First-person replay of the fused mesh at the same location](../assets/mesh-preview.gif)](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/masked-map-rviz.mp4)

[**Full RViz mesh replay · 69.5 s**](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/masked-map-rviz.mp4). This view follows the camera path through the surface extracted from nvblox. Gaps in the mesh indicate missing observations and do not establish free space.

## 3. Hallway recording and depth samples

[![Side-by-side hallway replay with person masks on the right](../assets/preview.gif)](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/mask-comparison.mp4)

[Download the full 69.6-second recording at 5 fps](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/mask-comparison.mp4). Watch 00:46–00:52. Teal dots show a subset of valid depth samples. The right-hand panel highlights the detected person in pink and excludes those samples.

All four MP4 files are the original experiment exports. The GIFs are short excerpts.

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
