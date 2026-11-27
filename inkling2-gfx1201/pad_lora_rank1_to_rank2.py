#!/usr/bin/env python3
"""Pad a rank-1 LoRA GGUF to rank-2 (2x alpha, zero-padded rank slice) so AMD mmvf runs natively without host-sync fallback."""
import argparse
import sys
import gguf
import numpy as np


def copy_field(writer: gguf.GGUFWriter, key: str, field: gguf.ReaderField, override_val=None) -> None:
    val = field.contents() if override_val is None else override_val
    vtype = field.types[0]
    subtype = field.types[1] if len(field.types) > 1 else None
    writer.add_key_value(key, val, vtype, sub_type=subtype)


def pad_rank1_to_rank2(src_path: str, dst_path: str) -> None:
    reader = gguf.GGUFReader(src_path, "r")
    arch_field = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    if arch_field is None:
        raise RuntimeError(f"Missing {gguf.Keys.General.ARCHITECTURE} in {src_path}")
    arch = str(arch_field.contents())

    writer = gguf.GGUFWriter(dst_path, arch=arch)

    alpha_key = "adapter.lora_alpha"
    alpha_field = reader.get_field(alpha_key)
    if alpha_field is None:
        raise RuntimeError(f"Missing {alpha_key} in {src_path}")
    orig_alpha = float(alpha_field.contents())
    new_alpha = orig_alpha * 2.0

    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == gguf.Keys.General.ARCHITECTURE:
            continue
        if key == alpha_key:
            copy_field(writer, key, field, override_val=new_alpha)
        else:
            copy_field(writer, key, field)

    for tensor in reader.tensors:
        arr = np.asarray(tensor.data)
        ones = [idx for idx, dim in enumerate(arr.shape) if dim == 1]
        if len(ones) != 1:
            raise RuntimeError(f"Tensor {tensor.name} has shape {arr.shape}; expected exactly one axis of size 1")
        axis = ones[0]
        pad_shape = list(arr.shape)
        pad_shape[axis] = 1
        zeros = np.zeros(pad_shape, dtype=arr.dtype)
        padded = np.concatenate([arr, zeros], axis=axis)
        writer.add_tensor(tensor.name, padded, raw_dtype=tensor.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # Verify round-trip metadata & tensor shapes
    check = gguf.GGUFReader(dst_path, "r")
    assert abs(float(check.get_field(alpha_key).contents()) - new_alpha) < 1e-6
    assert len(check.tensors) == len(reader.tensors)
    for t in check.tensors:
        assert all(d % 2 == 0 or d == 128 or d > 2 for d in t.data.shape), f"Unexpected shape {t.name}: {t.data.shape}"
    print(f"Wrote {dst_path}: {len(check.tensors)} tensors padded rank 1 -> 2, {alpha_key}: {orig_alpha} -> {new_alpha}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Pad rank-1 LoRA GGUF to rank-2 (mathematically equivalent).")
    ap.add_argument("src", help="Input rank-1 LoRA GGUF path")
    ap.add_argument("dst", help="Output rank-2 padded LoRA GGUF path")
    args = ap.parse_args()
    pad_rank1_to_rank2(args.src, args.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
