"""Fuse the unmasked RGB-D samples with nvblox 0.0.10."""

from pathlib import Path
import json

import numpy as np
import open3d as o3d
import torch
from nvblox_torch import __version__
from nvblox_torch.constants import constants
from nvblox_torch.mapper import Mapper, QueryType
from nvblox_torch.mapper_params import MapperParams, ProjectiveIntegratorParams
from nvblox_torch.sensor import Sensor

root = Path(__file__).parent
with np.load(root / "masked.npz") as result:
    depths, confidences, colors, intrinsics, poses = (
        result[name]
        for name in ("depth", "confidence", "color", "intrinsics", "camera_to_world")
    )
with np.load(root / "person-masks.npz") as result:
    people = result["padded"][:, ::2, ::2]
assert people.shape == depths.shape
assert np.count_nonzero(depths[people]) == 0

# Reuse the original hallway fusion settings and pixel origin.
height, width = (n - n % 4 for n in depths.shape[1:])
rotation = np.eye(4, dtype=np.float32)
rotation[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
poses = np.ascontiguousarray(rotation @ poses, dtype=np.float32)
voxel, max_depth = 0.025, 4.0
settings = ProjectiveIntegratorParams()
settings.projective_integrator_max_integration_distance_m = max_depth
params = MapperParams()
params.set_projective_integrator_params(settings)
mapper = Mapper(voxel_sizes_m=voxel, mapper_parameters=params)
accepted = 0
rejected = 0
for index, transform in enumerate(poses):
    pose = torch.from_numpy(transform)
    camera = Sensor.from_camera_matrix(
        torch.from_numpy(intrinsics[index]), width, height
    )
    z = depths[index, :height, :width]
    dynamic = people[index, :height, :width]
    allowed = (
        np.isfinite(z)
        & (z > 0)
        & (z <= max_depth)
        & (confidences[index, :height, :width] > 1.5)
    )
    assert not (allowed & dynamic).any()
    depth = torch.from_numpy(np.where(allowed, z, 0).astype(np.float32)).cuda()
    color = torch.from_numpy(
        np.ascontiguousarray(colors[index, :height, :width])
    ).cuda()
    color_mask = torch.from_numpy(np.ascontiguousarray(~dynamic, dtype=np.uint8)).cuda()
    mapper.add_depth_frame(depth, pose, camera)
    mapper.add_color_frame(color, pose, camera, mask_frame=color_mask)
    accepted += int(allowed.sum())
    rejected += int(dynamic.sum())
    if (index + 1) % 70 == 0:
        print(f"Integrated {index + 1}/{len(poses)}", flush=True)

mapper.update_esdf()
mapper.update_color_mesh()
torch.cuda.synchronize()
mesh = mapper.get_color_mesh()
vertices = mesh.vertices().cpu().numpy()
faces = mesh.triangles().cpu().numpy()
assert len(vertices) and len(faces) and np.isfinite(vertices).all()
assert 0 <= faces.min() and faces.max() < len(vertices)
mesh_file = root / "masked-corridor.ply"
map_file = root / "masked-corridor.nvblx"
if not o3d.io.write_triangle_mesh(str(mesh_file), mesh.to_open3d()):
    raise RuntimeError("nvblox mesh export failed")
mapper.save_map(str(map_file), 0)
loaded = Mapper(voxel_sizes_m=voxel, mapper_parameters=params)
loaded.load_from_file(str(map_file), 0)
blocks = mapper.tsdf_layer_view().num_blocks()
assert blocks > 0 and loaded.tsdf_layer_view().num_blocks() == blocks
samples = torch.from_numpy(
    np.ascontiguousarray(vertices[:: max(1, len(vertices) // 3000)])
).cuda()
samples = torch.nn.functional.pad(samples, (0, 1), value=0.0)
values = mapper.query_layer(QueryType.ESDF, samples, mapper_id=0)
torch.testing.assert_close(
    loaded.query_layer(QueryType.ESDF, samples, mapper_id=0), values, equal_nan=True
)
known = torch.isfinite(values) & (values != constants.esdf_unknown_distance())
assert int(known.sum()) > 0
read_mesh = o3d.io.read_triangle_mesh(str(mesh_file))
assert (
    read_mesh.has_vertex_colors()
    and len(read_mesh.vertices) == len(vertices)
    and len(read_mesh.triangles) == len(faces)
)
summary = dict(
    nvblox=__version__,
    frames=len(poses),
    valid_depth_samples=accepted,
    person_pixels_excluded=rejected,
    tsdf_blocks=blocks,
    vertices=len(vertices),
    triangles=len(faces),
    observed_esdf_samples=int(known.sum()),
    units="relative scale",
)
(root / "fusion-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
