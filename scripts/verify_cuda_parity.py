"""Bounded one-batch CPU/CUDA LuMamba parity gate."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import normalize

from neurostate.data.preprocessing import channelwise_zscore
from neurostate.embeddings.pooling import temporal_pyramid_pool
from neurostate.models.checkpoint import CHECKPOINT_FILENAME
from neurostate.models.lumamba_adapter import LuMambaAdapter
from neurostate.paths import ARTIFACT_ROOT


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    recording_id = "chb01_03"
    processed = ARTIFACT_ROOT / "processed" / "chbmit_gate" / recording_id
    signal = np.load(processed / "signal_uv.npy", mmap_mode="r")
    locations = np.load(processed / "channel_locations.npy")
    model_signal = torch.as_tensor(
        channelwise_zscore(np.asarray(signal[:, :1280])),
        dtype=torch.float32,
    ).unsqueeze(0)
    model_locations = torch.as_tensor(locations, dtype=torch.float32).unsqueeze(0)
    adapter = LuMambaAdapter(
        Path("third_party/BioFoundation"),
        ARTIFACT_ROOT / "checkpoints" / "lumamba" / CHECKPOINT_FILENAME,
        capture_attention=False,
    )
    with torch.inference_mode():
        cpu = adapter.encode(model_signal, model_locations).final.detach().clone()
        adapter.to("cuda")
        cuda_first = (
            adapter.encode(model_signal.cuda(), model_locations.cuda()).final.detach().cpu()
        )
        cuda_second = (
            adapter.encode(model_signal.cuda(), model_locations.cuda()).final.detach().cpu()
        )
    difference = torch.abs(cpu - cuda_first)
    cpu_array = cpu[0].numpy()
    cuda_array = cuda_first[0].numpy()
    patch_cosines = np.sum(cpu_array * cuda_array, axis=1) / (
        np.linalg.norm(cpu_array, axis=1) * np.linalg.norm(cuda_array, axis=1)
    )
    index_root = ARTIFACT_ROOT / "indexes" / "chbmit_gate"
    scaler = joblib.load(index_root / "pyramid_scaler.joblib")
    pca = joblib.load(index_root / "pyramid_pca.joblib")
    cpu_vector = normalize(
        pca.transform(scaler.transform(temporal_pyramid_pool(cpu_array)[None, :]))
    )[0]
    cuda_vector = normalize(
        pca.transform(scaler.transform(temporal_pyramid_pool(cuda_array)[None, :]))
    )[0]
    retrieval_cosine = float(cpu_vector @ cuda_vector)
    report = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "input_shape": list(model_signal.shape),
        "output_shape": list(cpu.shape),
        "cpu_cuda_max_abs_error": float(difference.max()),
        "cpu_cuda_mean_abs_error": float(difference.mean()),
        "cpu_cuda_relative_l2_error": float(
            torch.linalg.vector_norm(cpu - cuda_first)
            / torch.linalg.vector_norm(cpu)
        ),
        "mean_patch_cosine_similarity": float(np.mean(patch_cosines)),
        "minimum_patch_cosine_similarity": float(np.min(patch_cosines)),
        "cpu_cuda_allclose_rtol_1e_3_atol_1e_3": bool(
            torch.allclose(cpu, cuda_first, rtol=1e-3, atol=1e-3)
        ),
        "pooled_retrieval_vector_cosine_similarity": retrieval_cosine,
        "retrieval_vector_parity_threshold": 0.999,
        "retrieval_vector_parity_passed": retrieval_cosine >= 0.999,
        "cuda_repeat_bitwise_deterministic": bool(torch.equal(cuda_first, cuda_second)),
    }
    output = ARTIFACT_ROOT / "reports" / "cuda_parity" / "one_batch.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["retrieval_vector_parity_passed"]:
        raise RuntimeError("pooled retrieval-vector parity tolerance failed")
    if not report["cuda_repeat_bitwise_deterministic"]:
        raise RuntimeError("repeated CUDA inference was not deterministic")


if __name__ == "__main__":
    main()
