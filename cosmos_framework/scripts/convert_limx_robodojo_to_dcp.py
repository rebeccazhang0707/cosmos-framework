# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Import the published FluxVLAEngine RoboDojo Nano weights into a native DCP warm start."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

from cosmos_framework.inference.model import _diffusers_to_net_key

_ACTION_KEYS = {
    "net.action2llm.fc.weight",
    "net.action2llm.bias.weight",
    "net.llm2action.fc.weight",
    "net.llm2action.bias.weight",
    "net.action_modality_embed",
}


def map_weight_names(source_shapes: dict, native: dict, config: Path) -> dict[str, str]:
    mapping = json.loads(config.read_text())["inference_model"]["name_mapping"]
    rules = sorted(mapping.items(), key=lambda item: -len(item[0]))
    mapped = {}
    for key, shape in source_shapes.items():
        if key.startswith("vision_vae."):
            # Both recipes load the separately supplied frozen Wan2.2 VAE.
            continue
        external = key
        for source_name, diffusers_name in rules:
            external = external.replace(source_name, diffusers_name)
        native_name = _diffusers_to_net_key(external)
        if native_name is None:
            raise ValueError(f"No native tensor mapping for {key}")
        name = "net." + native_name
        metadata = native.get(name)
        if not isinstance(metadata, TensorStorageMetadata) or list(metadata.size) != shape:
            raise ValueError(f"Tensor {key} mapped to {name} with incompatible shape {shape}: {metadata}")
        if name in mapped:
            raise ValueError(f"Duplicate target tensor {name}")
        mapped[name] = key

    required = _ACTION_KEYS | {
        name
        for name in native
        if name.startswith(("net.language_model.", "net.vae2llm.", "net.llm2vae.", "net.time_embedder."))
        and not name.startswith("net.language_model.visual.")
    }
    if missing := required - mapped.keys():
        raise ValueError(f"Required LimX tensors are missing: {sorted(missing)}")
    return mapped


def convert(source: Path, config: Path, base: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    reader = dcp.FileSystemReader(base / "model")
    native = reader.read_metadata().state_dict_metadata
    state = {}

    with safe_open(source, framework="pt", device="cpu") as archive:
        shapes = {key: archive.get_slice(key).get_shape() for key in archive.keys()}
        mapped = map_weight_names(shapes, native, config)
        if any(
            archive.get_tensor(mapped[key])[31].count_nonzero().item() == 0
            for key in _ACTION_KEYS
            if key.endswith(".bias.weight")
        ):
            raise ValueError("LimX domain 31 does not have its expected trained action biases")

        # LimX's export omits the base vision encoder and audio projections.
        # All tensors present in LimX retain their original dtype.
        fallback = {
            name: torch.empty(item.size, dtype=item.properties.dtype)
            for name, item in native.items()
            if name.startswith("net.") and name not in mapped and isinstance(item, TensorStorageMetadata)
        }
        if fallback:
            dcp.load(fallback, storage_reader=reader, no_dist=True)
        state.update(fallback)
        state.update({name: archive.get_tensor(key) for name, key in mapped.items()})
        print(f"Mapped {len(mapped)} LimX tensors and {len(fallback)} base-only tensors", flush=True)

        output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=output.name + ".partial.", dir=output.parent))
        dcp.save(state, storage_writer=dcp.FileSystemWriter(staging / "model", thread_count=8), no_dist=True)
        written = dcp.FileSystemReader(staging / "model").read_metadata().state_dict_metadata
        if written.keys() != state.keys():
            raise RuntimeError(f"Unexpected DCP contents in {staging}")
        probe = {key: torch.empty_like(state[key]) for key in _ACTION_KEYS}
        dcp.load(probe, checkpoint_id=staging / "model", no_dist=True)
        for key, value in probe.items():
            if not torch.equal(value, state[key]):
                raise RuntimeError(f"DCP round trip changed {key}")
        (staging / "conversion.json").write_text(
            json.dumps(
                {
                    "source": str(source),
                    "config": str(config),
                    "base": str(base),
                    "domain_id": 31,
                    "limx_tensors": len(mapped),
                    "base_only_tensors": sorted(fallback),
                },
                indent=2,
            )
            + "\n"
        )
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
        print(f"Verified LimX action tensors in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.source, args.config, args.base, args.output)
