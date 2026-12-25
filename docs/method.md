# 사람 마스킹 구현과 재현 범위

[처음으로](../README.md) · [결과 재계산](../reproduce.py) · [원본 실험을 바탕으로 정리한 코드](../pipeline/)

## 1. 공개 자료로 재계산할 수 있는 값

Python 3.10 이상에서 저장소 루트를 기준으로 실행합니다. CPU와 NumPy만 있으면 됩니다.

```bash
python -m pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests -v
```

[이진 자료](../data/masks.npz)는 NumPy `packbits`로 마지막 축을 압축했습니다. `person`과 `padded`의 원래 크기는 각 348×518×518입니다. `baseline`과 `masked`는 348×259×259의 깊이 유효성 배열입니다. 후자는 각각 기존 복원과 마스킹 복원의 기록으로, 원본 색상이나 깊이값을 담고 있지 않습니다.

| 계산 | 기준 |
|---|---|
| 사람 영역 | ShuffleSeg 출력에서 클래스 1을 고른 뒤 9×9 타원형 커널로 한 번 팽창 |
| 마스크 패치 | 518×518 영상을 37×37개 패치로 나누고 패치 안에서 팽창 마스크의 최댓값 사용 |
| 유효 깊이 | 깊이가 0 초과 4 이하이고 신뢰도가 1.5 초과인 표본 |
| 마스크 안의 유효 깊이 | 팽창 마스크를 행·열 모두 두 픽셀 간격으로 뽑아 259×259 유효성 배열과 교집합 계산 |
| nvblox 입력 | 높이와 너비를 4의 배수로 맞춘 왼쪽 위 256×256에서 유효 표본 집계 |
| Nav2의 50초 대조 | 사람 점이 투영된 28칸에서 비용 99 이상인 칸을 입력별로 집계 |

[프레임별 기록](../data/frames.csv)과 348장의 마스크를 대조합니다. 궤적 차이 통계는 저장된 프레임별 정렬 결과에서, Nav2 통계는 [28개 셀의 비용](../data/nav2-cells.csv)과 기록된 겹침 수에서 다시 집계합니다. 이 명령은 신경망과 ROS를 실행하지 않습니다.

### RGB 점군 영상과 융합 지도 영상의 차이

[점군 영상](../assets/rgb-pointcloud-comparison.mp4)은 각 깊이 영상의 행과 열을 두 픽셀 간격으로 추출해 색상과 깊이를 읽어 3D로 역투영한 결과입니다. 두 카메라 궤적의 위치를 이용해 회전·이동·크기를 맞춘 뒤 한 변이 상대 단위 0.018인 복셀마다 신뢰도가 가장 높은 점 하나를 남겼습니다.

| [점군 생성 기록](../data/pointcloud-summary.json) | 기본 복원 | 마스킹 적용 |
|---|---:|---:|
| 역투영에 쓴 깊이 표본 | 5,462,865 | 5,333,470 |
| 그중 사람 마스크 안의 표본 | 86,095 | 0 |
| 복셀별로 선택한 RGB 점 | 515,270 | 498,011 |

위의 첫 두 행은 259×259 유효성 배열에서 행과 열을 각각 0번부터 두 픽셀 간격으로 추출해 확인할 수 있습니다. 마지막 행은 좌표가 필요한 실험 기록입니다. 전체 점 수의 차이에는 배경과 정렬 차이도 포함됩니다.

[융합 지도 영상](../assets/masked-map-rviz.mp4)은 마스킹한 깊이를 nvblox로 융합하고 추출한 삼각형 메시를 RViz에서 재생한 결과입니다.

## 2. 구현에서 확인한 경계 조건

하나의 영상을 겹치는 구간으로 나눠 처리했습니다. `PersonMask.bind_frames`는 영상 텐서의 저장 위치와 프레임 간격에서 해당 구간의 시작 프레임을 찾습니다. 원본과 저장 공간을 공유하지 않는 입력은 잘못된 마스크가 적용될 수 있어 거부합니다. 같은 프레임의 패치가 여러 구간에서 처리되므로 실제 마스크 적용 횟수 13,826회와 중복을 뺀 10,596개를 구분했습니다.

DINOv2에서 마스크 토큰은 사람 패치의 영상 특징을 대신합니다. 그 뒤에도 깊이 예측기는 가려진 위치에 값을 출력할 수 있으므로, 구간 정합 전에 픽셀 단위로 깊이와 신뢰도를 다시 0으로 설정합니다. 색상 융합에서도 별도의 반전 마스크를 사용합니다.

초기 버전은 일반 모듈 출력 훅이 실행되지 않아 검사에 실패했습니다. 구간별 추론이 직접 호출하는 `forward`에 출력 필터를 연결하고 실행이 끝나면 원래 메서드로 복구합니다. 기존 두 프레임 검사에서 가린 패치의 RGB 성분 655,032개를 바꿨을 때 자세 인코딩의 최대 차이는 0이었습니다. 이 결과는 두 프레임에 대한 입력 불변성 검사입니다.

## 3. 자신의 영상으로 전체 복원하기

아래 단계는 별도 모델과 GPU 환경을 사용하는 실험 코드입니다. 원본 복도 영상, 모델 가중치, 정적 지도는 저장소에 포함하지 않았습니다. 실험에는 [LingBot-Map 해당 커밋](https://github.com/robbyant/lingbot-map/tree/d35a78c3c90c80fee3bbbdb2935911d48a9fe480), PyTorch CUDA BF16, OpenCV, ONNX Runtime, Open3D, nvblox_torch 0.0.10.dev1+cu12ubuntu22를 사용했습니다. 결과 기록에 사용한 [분할 모델 식별자와 해시](../data/person-mask-summary.json)를 확인할 수 있습니다.

아래 예시는 저장소 루트에서 시작합니다. `VIDEO`에 영상 파일, `LINGBOT_ROOT`에 공식 저장소 경로, `CHECKPOINT`에 LingBot-Map 가중치, `SEGMENTER`에 NVIDIA PeopleSemSegNet ShuffleSeg v1.0.1 ONNX 파일의 절대 경로를 지정합니다. 모델별 사용 조건을 확인한 뒤 해당 프로젝트의 환경을 준비합니다. 작업 경로는 실행별로 분리해 기존 출력이 덮어써지지 않게 합니다.

```bash
cd pipeline/hallway-person-mask
export PYTHONPATH="$LINGBOT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
ffmpeg -i "$VIDEO" -vf "fps=5,scale=518:518:force_original_aspect_ratio=increase,crop=518:518" \
  -pix_fmt rgb24 -f rawvideo frames.rgb
ln -s "$SEGMENTER" peoplesemsegnet.onnx
python segment.py
python reconstruct.py probe --checkpoint "$CHECKPOINT"
python reconstruct.py both --checkpoint "$CHECKPOINT"
python compare.py
python fuse.py
```

분할기는 BGR 입력을 정사각형으로 축소해 모델 입력의 가운데에 놓습니다. 복원 설정은 구간당 키프레임 12개, 겹침 3개, 스케일 프레임 2개, 키프레임 간격 4입니다. `probe`는 사람이 있는 두 프레임에서 가린 패치의 색을 바꾸어 봅니다. `both`는 같은 입력으로 두 복원 결과를 저장합니다. 비교를 위해 사람과 카메라 움직임이 모두 있는 짧은 영상을 사용합니다.

[비교 코드](../pipeline/hallway-person-mask/compare.py)는 마스킹 궤적을 기존 궤적에 맞춰 회전·이동·스케일 정렬합니다. 각 프레임의 카메라 위치 차이를 기존 궤적의 축 정렬 경계 상자 대각선 길이로 나눠 백분율로 표시합니다. [복도 영상에서 측정한 위치 차이](../data/comparison-summary.json)는 중앙값 0.293%, 95백분위 0.792%였습니다. 기준이 되는 실측 궤적이 없어 위치 추정 정확도의 변화는 평가하지 않았습니다.

## 4. 정적 지도와 Nav2 장애물 경로

[nvblox 융합](../pipeline/hallway-person-mask/fuse.py)으로 저장한 정적 지도는 4,258개 TSDF 블록을 포함했습니다. 추출한 표면은 정점 153,279개, 삼각형 220,320개입니다. [결과](../data/fusion-summary.json)의 좌표는 단안 복원의 상대 단위입니다. [1인칭 RGB 점군 비교](../assets/rgb-pointcloud-comparison.mp4)는 마스킹 전후의 복원 결과를 같은 시점에서 보여 줍니다.

[Nav2 입력](../pipeline/hallway-navigation/hallway_frames.py)은 사람을 포함한 기존 복원의 깊이를 사용했습니다. 두 복원 모두에서 유효한 비인물 영역의 깊이 비율 중앙값으로 프레임별 크기를 맞추고, 마스킹 복원에서 얻은 카메라 자세를 사용했습니다. 깊이 관측을 점군으로 변환해 Nav2에 전달하고 정적 지도 파일의 해시를 재생 전후로 비교했습니다.

- [50초 대조 시험](../pipeline/hallway-navigation/verify_nav.py)은 프레임 250에서 높이 범위에 들어오는 사람 점 377개를 28칸으로 투영했습니다. 사람 깊이를 제외해도 16칸은 다른 점과 겹쳐 장애물로 남았습니다. 이 비교는 해당 칸의 점유 여부만 측정합니다.
- [전체 재생](../pipeline/hallway-navigation/replay_nav.py)에서는 348장 중 177장에서 한 칸 이상이 사람 투영 위치와 겹쳤습니다. 검출 여부와 높이·거리 필터를 통과한 점의 투영 여부는 서로 다른 지표입니다.
- [재관측 대조](../data/ros-verification.json)는 별도 통제 실험에서 더 먼 배경을 관측한 뒤 기존 장애물 셀의 비용이 100에서 0으로 낮아졌습니다. 자연 영상에서 모든 보행자의 흔적이 사라졌음을 보장하지 않습니다.

저장된 재생 코드는 ROS 2 Humble과 Nav2의 격리된 로컬 코스트맵을 대상으로 합니다. `replay.sh probe`와 `replay.sh full`은 원래 복도 시퀀스의 프레임 번호와 좌표 범위를 가정합니다. 다른 영상은 프레임 250, 투영 영역, 높이 범위, 그리드와 판단 기준을 장면에 맞게 조정해야 합니다. 실물 구동 명령을 보내지 않습니다.

구조도는 [stack-diagram](https://github.com/caru-ini/stack-diagram)으로 그렸고 [Lucide](https://lucide.dev/license)와 [SVGL](https://svgl.app)의 아이콘을 사용했습니다.
