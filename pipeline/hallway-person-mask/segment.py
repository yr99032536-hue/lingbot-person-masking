"""Generate person masks for the exact LingBot-Map input video frames."""

from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
import onnxruntime as ort

out = Path(__file__).parent
size = 518
raw = out / "frames.rgb"
frames = np.memmap(raw, dtype=np.uint8, mode="r").reshape(-1, size, size, 3)
if len(frames) < 2:
    raise ValueError("Expected at least two complete frames")
cv2.setNumThreads(2)
options = ort.SessionOptions()
options.intra_op_num_threads = 6
options.inter_op_num_threads = 1
weights = out / "peoplesemsegnet.onnx"
model = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
input_name = model.get_inputs()[0].name
_, input_channels, input_height, input_width = model.get_inputs()[0].shape
assert input_channels == 3
x_offset = (input_width - input_height) // 2
canvas = np.zeros((1, 3, input_height, input_width), dtype=np.float32)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
masks = []
raw_masks = []
for index, rgb in enumerate(frames):
    bgr = cv2.resize(
        rgb[:, :, ::-1], (input_height, input_height), interpolation=cv2.INTER_LINEAR
    )
    layout = (bgr.astype(np.float32) - 127.5) * 0.007843
    canvas[0, :, :, x_offset : x_offset + input_height] = layout.transpose(2, 0, 1)
    result = model.run(None, {input_name: canvas})[0][0, :, :, 0]
    person = (result[:, x_offset : x_offset + input_height] == 1).astype(np.uint8)
    person = cv2.resize(person, (size, size), interpolation=cv2.INTER_NEAREST)
    raw_masks.append(person.astype(bool))
    masks.append(cv2.dilate(person, kernel).astype(bool))
    if (index + 1) % 60 == 0:
        print(f"Segmented {index + 1}/{len(frames)}", flush=True)
masks = np.stack(masks)
raw_masks = np.stack(raw_masks)
counts = raw_masks.sum(axis=(1, 2))
if not counts.any():
    raise RuntimeError("No people were detected in the hallway clip")
np.savez_compressed(out / "person-masks.npz", person=raw_masks, padded=masks)
summary = dict(
    model="NVIDIA PeopleSemSegNet ShuffleSeg deployable_shuffleseg_unet_onnx_v1.0.1",
    model_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
    input_frames=len(frames),
    fps=5,
    person_frames=int(np.count_nonzero(counts)),
    pixels=int(counts.sum()),
    padded_pixels=int(masks.sum()),
    sample_frames=np.argsort(counts)[-6:].tolist(),
)
(out / "person-mask-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
