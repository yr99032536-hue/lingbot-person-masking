"""Run identical LingBot-Map reconstructions with and without person masking."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F


class PersonMask:
    """Bind pixel masks to original frame slices and inject DINOv2 patch masks."""

    def __init__(self, images, pixels, patch_size):
        self.images = images
        self.pixels = pixels
        self.frame_stride = images.stride(0)
        self.storage_start = images.storage_offset()
        self.storage_address = images.untyped_storage().data_ptr()
        self.patches = (
            F.max_pool2d(pixels[:, None].float(), patch_size).flatten(1).bool()
        )
        self.current = None
        self.seen_frames = set()
        self.masked_forward_patches = 0

    def bind_frames(self, module, args):
        images = args[0]
        same_storage = images.untyped_storage().data_ptr() == self.storage_address
        offset = images.storage_offset() - self.storage_start
        if (
            images.ndim != 5
            or images.shape[0] != 1
            or not same_storage
            or offset % self.frame_stride
        ):
            raise RuntimeError(
                "LingBot-Map forwarded a tensor not aligned with the original clip"
            )
        first = offset // self.frame_stride
        past_last = first + images.shape[1]
        if first < 0 or past_last > len(self.images):
            raise RuntimeError("Person-mask frame slice is outside the original clip")
        self.current = slice(first, past_last)
        self.seen_frames.update(range(first, past_last))

    def patch_inputs(self, module, args, kwargs):
        mask = self.patches[self.current]
        if mask.shape[0] != args[0].shape[0]:
            raise RuntimeError(
                "Person-mask patch batch does not match DINOv2 image batch"
            )
        self.masked_forward_patches += int(mask.sum())
        return args, {**kwargs, "masks": mask}

    def filter_depth(self, output):
        mask = self.pixels[self.current].unsqueeze(0)
        if output["depth"].shape[:-1] != mask.shape:
            raise RuntimeError(
                "LingBot-Map prediction shape does not match the person mask"
            )
        # Zero depth fails the original window stitcher's valid-depth ratio test.
        output["depth"].masked_fill_(mask.unsqueeze(-1), 0)
        output["depth_conf"].masked_fill_(mask, 0)
        return output

    def hooks(self, model, stack):
        for handle in (
            model.aggregator.register_forward_pre_hook(self.bind_frames),
            model.aggregator.patch_embed.register_forward_pre_hook(
                self.patch_inputs, with_kwargs=True
            ),
        ):
            stack.callback(handle.remove)
        # Windowed inference calls model.forward directly, bypassing module hooks.
        original_forward = model.forward

        def forward_with_filtered_depth(*args, **kwargs):
            return self.filter_depth(original_forward(*args, **kwargs))

        model.forward = forward_with_filtered_depth
        stack.callback(setattr, model, "forward", original_forward)


def archive(result, images, out_path):
    from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri

    poses, cameras = pose_encoding_to_extri_intri(result["pose_enc"], images.shape[-2:])
    step = 2
    depth = result["depth"][0, ::, ::step, ::step, 0].numpy()
    confidence = result["depth_conf"][0, ::, ::step, ::step].numpy()
    c2w = np.broadcast_to(np.eye(4, dtype=np.float32), (len(images), 4, 4)).copy()
    c2w[:, :3] = poses[0].numpy()
    K = cameras[0].numpy().copy()
    K[:, :2] /= step
    rgb = (
        images[:, :, ::step, ::step]
        .permute(0, 2, 3, 1)
        .mul(255)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    assert depth.shape == confidence.shape == rgb.shape[:3]
    assert np.isfinite(c2w).all() and np.isfinite(K).all() and np.isfinite(depth).all()
    np.savez(
        out_path,
        depth=depth,
        confidence=confidence,
        intrinsics=K,
        camera_to_world=c2w,
        color=rgb,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("baseline", "masked", "both", "probe"),
        default="both",
        nargs="?",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    out = Path(__file__).parent
    raw = np.memmap(out / "frames.rgb", dtype=np.uint8, mode="r").reshape(
        -1, 518, 518, 3
    )
    with np.load(out / "person-masks.npz") as data:
        pixel_mask = data["padded"]
    if len(raw) != len(pixel_mask) or len(raw) < 2:
        raise ValueError("Expected at least two frames and matching masks")
    device = torch.device("cuda")
    dtype = torch.bfloat16
    config = SimpleNamespace(
        mode="windowed",
        image_size=518,
        patch_size=14,
        enable_3d_rope=True,
        max_frame_num=1024,
        kv_cache_sliding_window=64,
        num_scale_frames=2,
        use_sdpa=True,
        camera_num_iterations=4,
        model_path=str(args.checkpoint),
    )
    from demo import load_model

    model = load_model(config, device)
    model.aggregator.to(dtype=dtype)
    if args.mode == "probe":
        # Two real frames with people. Only the entire masked patches are modified
        # between the two calls. A correct mask makes their predicted poses invariant.
        start = int(np.argmax(pixel_mask[:-1].sum(axis=(1, 2))))
        raw, pixel_mask = raw[start : start + 2], pixel_mask[start : start + 2]
    images = (
        torch.from_numpy(np.array(raw))
        .permute(0, 3, 1, 2)
        .contiguous()
        .to(device=device, dtype=torch.float32)
    )
    images.div_(255)
    pixels = torch.from_numpy(pixel_mask).to(device)
    masks = PersonMask(images, pixels, config.patch_size)
    settings = dict(
        window_size=12,
        overlap_keyframes=3,
        num_scale_frames=2,
        keyframe_interval=4,
        output_device=torch.device("cpu"),
    )

    if args.mode == "probe":
        with (
            ExitStack() as stack,
            torch.inference_mode(),
            torch.autocast("cuda", dtype=dtype),
        ):
            masks.hooks(model, stack)
            prediction = model.inference_windowed(images, **settings)
            assert (
                torch.count_nonzero(prediction["depth"][0, ..., 0][pixels.cpu()]) == 0
            )
            assert torch.count_nonzero(prediction["depth_conf"][0][pixels.cpu()]) == 0
            first = prediction["pose_enc"].clone()
            selected_patches = masks.patches.reshape(len(images), 37, 37)
            region = selected_patches.repeat_interleave(14, 1).repeat_interleave(14, 2)[
                :, None
            ]
            assert torch.count_nonzero(region) > 0
            before = images.clone()
            images.copy_(torch.where(region, 1 - images, images))
            altered = int(torch.count_nonzero(images - before))
            assert altered > 0
            second = model.inference_windowed(images, **settings)["pose_enc"]
            torch.testing.assert_close(first, second, rtol=0, atol=1e-6)
            print(
                f"Verified pose unchanged under {altered:,} RGB perturbations within masked patches; "
                f"max difference {(first - second).abs().max().item():.6g}."
            )
            print(
                "Verified zero depth and confidence at all person-mask pixels in the replay probe."
            )
        return

    for trial in ("baseline", "masked"):
        if args.mode not in ("both", trial):
            continue
        print(f"Running {trial} with {len(images)} frames", flush=True)
        started = time.time()
        torch.cuda.reset_peak_memory_stats()
        with (
            ExitStack() as stack,
            torch.inference_mode(),
            torch.autocast("cuda", dtype=dtype),
        ):
            if trial == "masked":
                masks.hooks(model, stack)
            result = model.inference_windowed(images, **settings)
        if trial == "masked":
            assert masks.seen_frames == set(range(len(images)))
            mask_cpu = pixel_mask[:, ::2, ::2]
            depth = result["depth"][0, :, ::2, ::2, 0].numpy()
            assert np.count_nonzero(depth[mask_cpu]) == 0
            confidence = result["depth_conf"][0, :, ::2, ::2].numpy()
            assert np.count_nonzero(confidence[mask_cpu]) == 0
        archive(result, images, out / f"{trial}.npz")
        summary = dict(
            frames=len(images),
            seconds=time.time() - started,
            gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            masked_input_frames=int(np.count_nonzero(pixel_mask.any(axis=(1, 2))))
            if trial == "masked"
            else 0,
            unique_masked_patches=int(masks.patches.sum()) if trial == "masked" else 0,
            masked_patches_including_overlap=masks.masked_forward_patches
            if trial == "masked"
            else 0,
            pixels_removed_from_fusion=int(pixel_mask[:, ::2, ::2].sum())
            if trial == "masked"
            else 0,
        )
        (out / f"{trial}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        del result


if __name__ == "__main__":
    main()
