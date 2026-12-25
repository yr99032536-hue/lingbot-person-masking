# Person masking for visual SLAM with LingBot-Map

[한국어](../README.md) · [Experiment setup](method.md) · [Recordings and checksums](https://github.com/yr99032536-hue/lingbot-person-masking/releases/tag/v1.1)

The pipeline uses two depth estimates from the same monocular video. It excludes people from the static nvblox map and retains them in the point cloud sent to the Nav2 `ObstacleLayer`.

## RGB point clouds

[![Baseline reconstruction on the left and masked reconstruction on the right](../assets/pointcloud-preview.gif)](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-comparison.mp4)

At [00:47](../assets/pointcloud-preview.png), the baseline cloud on the left retains the outline of a pedestrian in the center of the hallway. The masked cloud on the right shows no such outline at that location.

[RViz comparison · 69.6 s](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-comparison.mp4) · [High-bitrate original · 234 MB](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-original.mp4)

<table>
  <tr>
    <th width="33%"><a href="https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/masked-map-rviz.mp4">nvblox mesh · 69.5 s</a></th>
    <th width="67%"><a href="https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/mask-comparison.mp4">RGB frames and depth samples · 69.6 s</a></th>
  </tr>
  <tr>
    <td><a href="https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/masked-map-rviz.mp4"><img src="../assets/mesh-preview.gif" width="100%" alt="nvblox mesh"></a></td>
    <td><a href="https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/mask-comparison.mp4"><img src="../assets/preview.gif" width="100%" alt="RGB frames and depth samples"></a></td>
  </tr>
</table>

The left panel shows the mesh that nvblox extracted after fusion. The right panel shows sampled depth observations in teal and the person mask in pink.

## Results

PeopleSemSegNet detected people in 205 of the 348 frames sampled at 5 fps from a phone recording.

| Measurement | Baseline | Masked |
|---|---:|---:|
| Valid depth samples inside the person mask | 342,762 | **0** |
| All valid depth samples | 21,684,242 | 21,168,744 |
| Valid samples inside the mask at point cloud export | 86,095 | **0** |
| RGB points after voxel filtering | 515,270 | 498,011 |

The [depth counts](../data/comparison-summary.json) cover each 259×259 depth frame. The [point cloud export](../data/pointcloud-summary.json) samples every second row and column. Neither count captures people missed by the detector.

### Nav2 local costmap

At 00:50, 377 pedestrian points projected onto 28 cells. Nav2 marked 16 of those cells with person depth excluded and **all 28** with person depth included. Other points also occupied the first 16 cells. The SHA-256 digest of the static map stayed unchanged throughout replay.

[Cell costs](../data/nav2-cells.csv) · [ROS 2 verification](../data/ros-verification.json) · [Per-frame results](../data/frames.csv)

The test used recorded frames and relative coordinates in ROS 2 Humble. It did not evaluate live navigation or real-time performance. Gaps in the mesh do not establish free space.

## Implementation

| Source | Operation |
|---|---|
| [segment.py](../pipeline/hallway-person-mask/segment.py) | Dilate the PeopleSemSegNet mask once with a 9×9 elliptical kernel. |
| [reconstruct.py](../pipeline/hallway-person-mask/reconstruct.py) | Replace each overlapping 14×14 DINOv2 patch with a mask token. Set depth and confidence inside the mask to zero before window alignment. |
| [fuse.py](../pipeline/hallway-person-mask/fuse.py) | Exclude masked regions from depth and color fusion in nvblox. |
| [hallway_frames.py](../pipeline/hallway-navigation/hallway_frames.py) | Scale baseline depth using background samples. Use camera poses from the masked run to project obstacle points. |

Windowed inference calls `model.forward()` directly, bypassing PyTorch output hooks. The adapter filters the return value of `forward()`. A [regression test](../tests/test_results.py) checks frame-to-mask alignment across overlapping windows.

## Verification

Run from the repository root with Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests -v
```

[reproduce.py](../reproduce.py) recomputes depth counts from [binary masks and validity maps](../data/masks.npz), checks them against the per-frame CSV, and summarizes recorded Nav2 cell costs. The script runs on CPU with NumPy. The `forward()` regression test requires PyTorch.

The [reconstruction guide](method.md) lists GPU dependencies and model requirements. The repository excludes the raw phone video, model weights and full map files.
