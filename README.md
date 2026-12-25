# 비주얼 SLAM에서 지나가는 사람을 다루는 방법

**LingBot-Map · PeopleSemSegNet · nvblox · ROS 2 Nav2**　[English](docs/english.md) · [구현과 재현](docs/method.md)

## 1. 복도를 지나간 사람이 3D 지도에 남았을까?

**00:47에 통로 중앙을 보세요.** 왼쪽은 사람의 머리와 몸통 모양이 점군에 남아 있습니다. 오른쪽은 같은 복도를 사람 마스크로 처리한 결과입니다. 앞쪽의 사람 형상이 사라지고 그 뒤로 이어지는 복도 바닥이 보입니다.

[![실험 당시 RViz에서 같은 경로로 본 두 RGB 점군 지도. 왼쪽은 기본 복원, 오른쪽은 마스킹 적용.](assets/pointcloud-preview.gif)](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-comparison.mp4)

[**RGB 점군 전후 영상 · 69.6초**](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-comparison.mp4) · [고화질 원본 · 234 MB](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/rgb-pointcloud-original.mp4) · [47초 정지 화면](assets/pointcloud-preview.png)

두 지도를 카메라 경로에 맞춰 정렬하고 같은 시점에서 비교했습니다. [점군 생성 기록](data/pointcloud-summary.json)에서 사람 마스크 안의 유효 깊이 표본은 **86,095개에서 0개**로 줄었습니다. 이 값은 점군을 만들 때 두 픽셀 간격으로 뽑은 표본을 센 결과입니다. 검출기가 놓친 사람이 지도에 남았는지는 이 수치만으로 판단할 수 없습니다.

## 2. 마스킹 후 완성한 3D 지도

[![47초 전후, nvblox로 융합한 3D 표면을 RViz에서 따라가는 장면](assets/mesh-preview.gif)](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/masked-map-rviz.mp4)

[**RViz 1인칭 지도 영상 전체 · 69.5초**](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/masked-map-rviz.mp4) · [저장소 파일](assets/masked-map-rviz.mp4)

nvblox로 깊이와 색상을 누적한 뒤 추출한 삼각형 메시를 따라갑니다. 같은 구간에서 통로 중앙에 사람 모양의 표면이 남았는지 살펴볼 수 있습니다. 복도 끝의 검은 부분처럼 관측이 부족한 곳은 비어 보입니다. 이런 공백만으로 로봇이 지나갈 수 있다고 판단하지 않습니다.

## 3. 같은 시각의 복도 촬영 영상

[![실제 복도에서 사람이 카메라 쪽으로 걸어오는 장면. 왼쪽은 기본 복원, 오른쪽은 사람 마스크 적용](assets/preview.gif)](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/mask-comparison.mp4)

[12월 7일 비교 영상 전체 다운로드 · 69.6초 · 5 fps](https://github.com/yr99032536-hue/lingbot-person-masking/releases/download/v1.1/mask-comparison.mp4) · [저장소 파일](assets/mask-comparison.mp4)

스마트폰으로 촬영한 348프레임을 같은 시각에 맞춰 비교했습니다. **00:46~00:52**에 사람이 카메라 쪽으로 걸어옵니다. 왼쪽에서는 사람 위에도 청록색 점이 찍히고, 오른쪽에서는 분홍색으로 표시된 사람 영역의 점이 빠집니다. 청록색 점은 깊이 지도에 사용할 수 있는 표본 중 일부입니다.

[실험 영상 4개와 SHA-256 확인](https://github.com/yr99032536-hue/lingbot-person-masking/releases/tag/v1.1) · MP4는 실험 당시 저장한 파일 그대로이며, 위 GIF는 각 영상의 일부입니다.

## 사람이 지도에 남지 않도록 어디에서 가렸나

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/stack-dark.png">
  <img src="assets/stack.png" alt="사람 분할 결과를 DINOv2 영상 인코더와 깊이 정합 및 nvblox 정적 지도 융합에 각각 적용하는 과정" width="100%">
</picture>

| 처리 지점 | 구현한 내용 | 목적 |
|---|---|---|
| [사람 분할](pipeline/hallway-person-mask/segment.py) | NVIDIA PeopleSemSegNet으로 사람 픽셀을 찾고 9×9 타원형 커널로 경계를 넓혔습니다. | 팔과 옷 가장자리가 빠지는 현상을 줄입니다. |
| [시각 인코더](pipeline/hallway-person-mask/reconstruct.py) | 사람과 한 픽셀이라도 겹치는 14×14 패치에 DINOv2의 마스크 토큰을 넣었습니다. | 카메라 자세를 추정할 때 움직이는 사람의 외관을 단서로 쓰지 않게 합니다. |
| [구간 정합](pipeline/hallway-person-mask/reconstruct.py) | 겹치는 영상 구간을 이어 붙이기 전에 사람 영역의 깊이와 신뢰도를 0으로 바꿨습니다. | 구간 사이의 크기 비율을 추정할 때 사람 깊이를 제외합니다. |
| [정적 지도](pipeline/hallway-person-mask/fuse.py) | nvblox에서 유효한 깊이만 누적하고 색상 융합에도 제외 마스크를 적용했습니다. | 장기간 저장하는 표면에 사람의 깊이와 색상이 남지 않도록 합니다. |

**실제로 발견한 문제**　처음에는 깊이 필터를 모델의 일반 출력 훅에 연결했지만, 구간별 추론 코드가 `forward()`를 직접 불러 필터를 건너뛰었습니다. 호출 경로에 필터를 연결한 뒤 겹친 구간에서도 올바른 프레임의 마스크가 적용되는지 [회귀 테스트](tests/test_results.py)로 확인했습니다.

## 같은 영상에서 무엇이 달라졌나

| 348장 기준 | 기존 복원 | 사람 마스크 적용 |
|---|---:|---:|
| 사람 마스크 안의 유효 깊이 표본 | 342,762 | **0** |
| 전체 유효 깊이 표본 | 21,684,242 | 21,168,744 |
| 마스크 토큰으로 바꾼 패치 수¹ | 0 | 10,596 |

¹ 겹치는 영상 구간에서 같은 프레임의 같은 패치를 다시 처리한 횟수는 제외했습니다. 전체 348장 중 205장에서 사람 클래스를 검출했습니다.

**0개는 검출한 영역에서 깊이 제외가 작동했다는 뜻입니다.** 검출기가 놓친 사람이나 잘못 가린 배경은 이 수치에 나타나지 않습니다. 두 카메라 경로를 회전·이동·크기로 정렬한 뒤 기준 경로의 공간 범위로 나눈 위치 차이는 중앙값 0.293%, 95백분위 0.792%였습니다. 정답 궤적이 없어 위치 정확도의 개선 여부는 판단할 수 없습니다.

[프레임별 결과](data/frames.csv) · [복원 비교](data/comparison-summary.json) · [nvblox 융합 결과](data/fusion-summary.json)

## 주행 중에는 사람을 어떻게 다시 보나

정적 지도와 별개로 **사람을 포함한 깊이**를 3D 점으로 변환해 Nav2의 `ObstacleLayer`에 전달했습니다. 영상 50초에 사람이 투영된 격자 28칸을 비교했습니다.

- 같은 장면에서 사람 깊이를 빼면 **16/28칸**, 포함하면 **28/28칸**이 장애물로 표시됐습니다. 기존에 표시된 칸과 새로 표시된 12칸을 나눠 셌습니다.
- 별도의 통제 실험에서 더 먼 배경을 다시 관측하자 이전 장애물 칸의 비용이 100에서 0으로 내려갔습니다. 전체 영상 재생 전후로 정적 지도 파일은 바뀌지 않았습니다.

이 결과는 **저장 영상과 상대 좌표로 진행한 ROS 2 Humble 재생 시험**입니다. 실물 로봇의 회피 주행, 미터 단위 정확도, 실시간 성능은 이 시험에서 검증하지 않았습니다. [28칸 원자료](data/nav2-cells.csv) · [Nav2 검사 기록](data/ros-verification.json)

## CPU에서 결과 확인하기

```bash
python -m pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests -v
```

NumPy만으로 [압축한 이진 마스크와 깊이 유효성](data/masks.npz)에서 표본 수를 다시 계산하고, 프레임별 CSV와 대조할 수 있습니다. PyTorch가 설치돼 있으면 구간별 마스크 연결 테스트도 실행합니다.

[실험 방법과 실행 안내](docs/method.md)에 자체 영상으로 실행하는 절차와 전체 복원에 필요한 의존성을 정리했습니다. 비교 영상과 별개인 촬영 원본 파일, 모델 가중치, 실내 전체 지도는 포함하지 않았습니다.
