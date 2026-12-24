"""Tiny random copies of the LTX 2.3 files, made with ComfyUI's own classes. Runs inside the ComfyUI environment.

python stand_in_ltx.py <folder for the files> <ComfyUI folder> <name of the LTX file>
"""

import json
import os
import sys
from pathlib import Path

folder, comfy_folder, ltx_name = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, comfy_folder)
os.chdir(comfy_folder)

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import comfy.ops  # noqa: E402
import gguf  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from comfy.ldm.lightricks.av_model import LTXAVModel  # noqa: E402
from comfy.ldm.lightricks.latent_upsampler import LatentUpsampler  # noqa: E402
from comfy.ldm.lightricks.vae.audio_vae import AudioVAE  # noqa: E402
from comfy.ldm.lightricks.vae.causal_video_autoencoder import VideoVAE  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

for name in ("diffusion_models", "vae", "latent_upscale_models"):
    (folder / name).mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
dice = np.random.default_rng(0)

# ------------------------------------------------ LTX 2.3: 2 narrow layers instead of 48, every 2.3 switch on
SETTINGS = {
    "num_layers": 2,
    "num_attention_heads": 8,
    "attention_head_dim": 32,
    "audio_num_attention_heads": 8,
    "audio_attention_head_dim": 32,
    "in_channels": 128,
    "out_channels": 128,
    "audio_in_channels": 128,
    "audio_out_channels": 128,
    "cross_attention_dim": 256,
    "audio_cross_attention_dim": 256,
    "caption_channels": 3840,
    "positional_embedding_theta": 10000.0,
    "positional_embedding_max_pos": [20, 2048, 2048],
    "audio_positional_embedding_max_pos": [20],
    "causal_temporal_positioning": True,
    "use_middle_indices_grid": True,
    "timestep_scale_multiplier": 1000,
    "av_ca_timestep_scale_multiplier": 1000.0,
    "apply_gated_attention": True,
    "caption_proj_before_connector": True,
    "caption_projection_first_linear": False,
    "caption_projection_second_linear": False,
    "cross_attention_adaln": True,
    "rope_type": "split",
    "connector_attention_head_dim": 32,
    "connector_num_attention_heads": 8,
    "connector_num_layers": 2,
    "connector_apply_gated_attention": True,
}
KIND = gguf.GGMLQuantizationType
SMALL = [KIND.Q4_K, KIND.Q6_K, KIND.Q5_K, KIND.Q3_K, KIND.Q8_0]  # the ways the real files store their numbers


def number(x) -> np.ndarray:
    return np.frombuffer(np.float16(x).tobytes(), np.uint8)


def random_blocks(shape, kind) -> np.ndarray:
    """Valid blocks for the "K" kinds, which the gguf package can read but not write."""
    size, length = gguf.GGML_QUANT_SIZES[kind]
    raw = dice.integers(0, 256, (int(np.prod(shape)) // size, length), np.uint8)
    if kind in (KIND.Q4_K, KIND.Q5_K):
        raw[:, 0:2] = raw[:, 2:4] = number(2e-4)
    else:
        raw[:, -2:] = number(6e-5)
    return raw.reshape(*shape[:-1], -1)


def stored(name: str, shape, k: int):
    """How the real converter stores this part."""
    if "table" in name or "registers" in name:
        return KIND.F32
    if len(shape) == 2 and "transformer_blocks" in name and shape[-1] % 256 == 0:
        return SMALL[k % len(SMALL)]
    if len(shape) == 2 and shape[-1] % 32 == 0:
        return KIND.BF16 if k % 2 else KIND.Q8_0
    return KIND.F16 if len(shape) == 1 and name.endswith("bias") else KIND.F32


model = LTXAVModel(**SETTINGS, dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast)
file = gguf.GGUFWriter(str(folder / "diffusion_models" / ltx_name), "ltxv")
file.add_string("config", json.dumps({"transformer": SETTINGS}))
for k, (name, part) in enumerate(model.state_dict().items()):
    kind, x = stored(name, part.shape, k), (torch.randn(part.shape) * 0.02).numpy()
    if kind in SMALL[:4]:
        x = random_blocks(part.shape, kind)
    elif kind == KIND.F16:
        x = x.astype(np.float16)
    elif kind != KIND.F32:
        x = gguf.quants.quantize(x, kind)
    file.add_tensor(name, x, raw_dtype=kind)
file.write_header_to_file()
file.write_kv_data_to_file()
file.write_tensors_to_file()
file.close()


# ------------------------------------------------ the helpers: picture, sound, upscaler
def save(module, name: str, config: dict):
    parts = {}
    for key, x in module.state_dict().items():
        if x.is_floating_point():
            x = torch.randn_like(x.float()) * 0.05 if x.ndim > 1 else torch.full_like(x, float("std" in key))
            x = x.to(torch.bfloat16)
        parts[key.replace("autoencoder.", "audio_vae.", 1)] = x.contiguous()
    save_file(parts, str(folder / name), {"config": json.dumps(config)})


def block(layers=1):
    return ["res_x", {"num_layers": layers, "inject_noise": False}]


grow = ["compress_all", {"residual": True, "multiplier": 2}]
picture = {
    "_class_name": "CausalVideoAutoencoder",
    "dims": 3,
    "in_channels": 3,
    "out_channels": 3,
    "latent_channels": 128,
    "encoder_base_channels": 8,
    "decoder_base_channels": 16,
    "encoder_blocks": [
        block(),
        ["compress_space_res", {"multiplier": 2}],
        block(),
        ["compress_time_res", {"multiplier": 2}],
        block(),
        ["compress_all_res", {"multiplier": 2}],
        block(),
        ["compress_all_res", {"multiplier": 2}],
        block(),
    ],
    "decoder_blocks": [block(), grow, block(), grow, block(), grow, block()],
    "norm_layer": "pixel_norm",
    "patch_size": 4,
    "latent_log_var": "uniform",
    "causal_decoder": False,
    "timestep_conditioning": False,
}
save(VideoVAE(version=2, config=picture), "vae/ltx-2.3-22b-distilled_video_vae.safetensors", {"vae": picture})

sound = {
    "audio_vae": {
        "model": {
            "params": {
                "sampling_rate": 16000,
                "ddconfig": {
                    "double_z": True,
                    "mel_bins": 64,
                    "z_channels": 8,
                    "resolution": 256,
                    "in_channels": 2,
                    "out_ch": 2,
                    "ch": 32,
                    "ch_mult": [1, 2, 4],
                    "num_res_blocks": 1,
                    "attn_resolutions": [],
                    "mid_block_add_attention": False,
                    "norm_type": "pixel",
                    "causality_axis": "height",
                },
            }
        },
        "preprocessing": {"stft": {"filter_length": 1024, "hop_length": 160}},
    },
    "vocoder": {"upsample_initial_channel": 32, "stereo": True},
}
save(AudioVAE({"config": json.dumps(sound)}), "vae/ltx-2.3-22b-distilled_audio_vae.safetensors", sound)

bigger = {"in_channels": 128, "mid_channels": 32, "num_blocks_per_stage": 1, "dims": 3, "spatial_upsample": True}
upscaler = LatentUpsampler.from_config(bigger, comfy.ops.disable_weight_init)
save(upscaler, "latent_upscale_models/ltx-2.3-spatial-upscaler-x2-1.1.safetensors", bigger)
