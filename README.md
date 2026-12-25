# LingBot-Map 기반 Visual SLAM 사람 마스킹

[English](docs/english.md) · [실험 설정과 재현 절차](docs/method.md) · [영상 및 체크섬](https://github.com/yr99032536-hue/lingbot-person-masking/releases/tag/v1.1)

단안 영상으로 정적 지도를 만들 때 LingBot-Map의 깊이 추정과 nvblox의 지도 융합 단계에서 사람 영역을 제외한다. Nav2의 `ObstacleLayer`에는 사람을 포함한 점군을 전달한다.

## RGB 점군 비교

[![왼쪽은 기본 복원, 오른쪽은 사람 마스킹을 적용한 복원](assets/pointcloud-preview.gif)](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-comparison.mp4)

**왼쪽** 기본 복원 · **오른쪽** 사람 마스킹 적용

[00:47의 동일 시점](assets/pointcloud-preview.png)에서 통로 중앙을 지나던 보행자의 머리와 몸통 윤곽은 기본 점군에만 남아 있다.

[RViz 점군 비교 영상 · 69.6초](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-comparison.mp4) · [고화질 원본 · 234 MB](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-original.mp4)

<table>
  <tr>
    <th width="33%"><a href="https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/masked-map-rviz.mp4">nvblox 메시 · 69.5초</a></th>
    <th width="67%"><a href="https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/mask-comparison.mp4">촬영 영상과 깊이 표본 · 69.6초</a></th>
  </tr>
  <tr>
    <td><a href="https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/masked-map-rviz.mp4"><img src="assets/mesh-preview.gif" width="100%" alt="nvblox 메시"></a></td>
    <td><a href="https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/mask-comparison.mp4"><img src="assets/preview.gif" width="100%" alt="촬영 영상과 깊이 표본"></a></td>
  </tr>
</table>

메시의 빈 영역은 관측이 부족한 곳으로, 주행 가능한 공간을 뜻하지 않는다. 촬영 영상의 청록색 점은 유효 깊이 표본, 분홍색은 검출된 사람 영역이다.

## 실험 결과

스마트폰으로 촬영한 복도 영상 348프레임을 5 fps로 처리했다. PeopleSemSegNet은 이 중 205프레임에서 사람을 검출했다.

| 측정 항목 | 기본 복원 | 마스킹 적용 |
|---|---:|---:|
| 사람 마스크 내부의 유효 깊이 표본 | 342,762 | **0** |
| 전체 유효 깊이 표본 | 21,684,242 | 21,168,744 |
| RGB 점군 생성 시 마스크 내부의 유효 깊이 표본 | 86,095 | **0** |
| 복셀 필터링 후 RGB 점 수 | 515,270 | 498,011 |

[깊이 통계](data/comparison-summary.json)는 259×259 깊이 영상 전체를, [점군 통계](data/pointcloud-summary.json)는 행과 열을 두 픽셀 간격으로 추출한 표본을 집계했다. 마스크 내부의 표본 수로는 검출기가 놓친 사람의 잔류 여부를 평가할 수 없다.

### Nav2 로컬 코스트맵

00:50에 보행자 점 377개가 28개 셀에 투영됐다. 사람 깊이를 제외해도 다른 점과 겹친 16개 셀은 장애물로 표시됐다. 사람 깊이를 포함하면 **28개 셀 모두** 장애물로 표시됐다. 전체 영상 재생 전후로 정적 지도 파일의 SHA-256은 동일했다.

[셀별 비용](data/nav2-cells.csv) · [ROS 2 검증 기록](data/ros-verification.json) · [프레임별 결과](data/frames.csv)

ROS 2 Humble에서 저장 영상을 상대 좌표로 재생한 결과다. 실제 로봇 주행과 실시간 처리 성능은 검증하지 않았다.

## 구현

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/stack-dark.png">
  <img src="assets/stack.png" alt="사람 분할부터 LingBot-Map 복원, nvblox 지도 융합까지의 처리 과정" width="100%">
</picture>

| 코드 | 처리 내용 |
|---|---|
| [segment.py](pipeline/hallway-person-mask/segment.py) | PeopleSemSegNet으로 추출한 사람 마스크를 9×9 타원형 커널로 한 번 팽창시킨다. |
| [reconstruct.py](pipeline/hallway-person-mask/reconstruct.py) | 마스크와 겹치는 14×14 DINOv2 패치를 마스크 토큰으로 대체한다. 구간 정합 전에 사람 영역의 깊이와 신뢰도를 0으로 설정한다. |
| [fuse.py](pipeline/hallway-person-mask/fuse.py) | nvblox로 정적 지도를 생성할 때 깊이와 색상 융합에서 사람 영역을 제외한다. |
| [hallway_frames.py](pipeline/hallway-navigation/hallway_frames.py) | 기본 복원의 깊이 스케일을 배경 기준으로 맞춘 뒤 마스킹한 복원의 카메라 자세로 장애물 점군을 생성한다. |

LingBot-Map의 구간별 추론은 `model.forward()`를 직접 호출해 PyTorch의 출력 훅을 건너뛴다. 깊이 필터는 `forward()`의 반환값에 직접 적용한다. [회귀 테스트](tests/test_results.py)는 구간이 겹칠 때도 각 프레임에 맞는 마스크를 적용하는지 검사한다.

## 결과 검증

저장소 루트에서 Python 3.10 이상으로 실행한다.

```bash
python -m pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests -v
```

[reproduce.py](reproduce.py)는 [이진 마스크와 깊이 유효성 배열](data/masks.npz)에서 프레임별 표본 수를 계산하고 CSV와 대조한다. Nav2 셀 비용은 저장된 기록에서 집계한다. CPU와 NumPy로 실행할 수 있으며, `forward()` 회귀 테스트에는 PyTorch가 필요하다.

[별도 영상으로 복원하는 절차](docs/method.md)에는 모델과 GPU 환경 설정이 포함돼 있다. 저장소에는 촬영 원본, 모델 가중치, 전체 지도 파일을 포함하지 않았다.
