"""A tiny random copy of Qwen3-TTS Base, made with its own classes. Runs inside the Qwen3-TTS environment.

python stand_in_qwen.py <folder for the model>
"""

import json
import sys
from pathlib import Path

import torch
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration
from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Config
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

folder = Path(sys.argv[1])
(folder / "speech_tokenizer").mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)


def write(name: str, what: dict):
    (folder / name).write_text(json.dumps(what, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------ the part that turns text into sound codes
layer = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "rope_theta": 1000000,
    "num_code_groups": 16,
}
talker = {
    **layer,
    "vocab_size": 3072,
    "text_vocab_size": 151936,
    "text_hidden_size": 64,
    "rope_scaling": {"interleaved": True, "mrope_section": [4, 2, 2], "rope_type": "default", "type": "default"},
    "codec_bos_id": 2149,
    "codec_eos_token_id": 2150,
    "codec_pad_id": 2148,
    "codec_think_id": 2154,
    "codec_nothink_id": 2155,
    "codec_think_bos_id": 2156,
    "codec_think_eos_id": 2157,
    "codec_language_id": {"english": 2050, "chinese": 2055},
    "spk_id": {},
    "spk_is_dialect": {},
    "code_predictor_config": {**layer, "vocab_size": 2048},
}
speaker = {"enc_dim": 64, "enc_channels": [32, 32, 32, 32, 96], "enc_attention_channels": 16, "enc_se_channels": 16}
config = Qwen3TTSConfig(
    talker_config=talker,
    speaker_encoder_config=speaker,
    tokenizer_type="qwen3_tts_tokenizer_12hz",
    tts_model_size="1b7",
    tts_model_type="base",
)
Qwen3TTSForConditionalGeneration(config).save_pretrained(folder)
saved = json.loads((folder / "config.json").read_text(encoding="utf-8"))
write("config.json", {**saved, "speaker_encoder_config": speaker})
write("generation_config.json", {"do_sample": True, "temperature": 0.9, "top_k": 50, "max_new_tokens": 8192})

# ------------------------------------------------ the word list: single letters, and the special signs at their real places
letters = {letter: n for n, letter in enumerate(bytes_to_unicode().values())}
write("vocab.json", {**letters, **{f"<fill{n}>": n for n in range(len(letters), 151643)}})
(folder / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
signs = {
    151643: "<|endoftext|>",
    151644: "<|im_start|>",
    151645: "<|im_end|>",
    151671: "<tts_pad>",
    151672: "<tts_text_bos>",
    151673: "<tts_text_eod>",
}
plain = {"lstrip": False, "rstrip": False, "normalized": False, "single_word": False, "special": True}
write(
    "tokenizer_config.json",
    {
        "tokenizer_class": "Qwen2Tokenizer",
        "processor_class": "Qwen3TTSProcessor",
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "unk_token": None,
        "bos_token": None,
        "added_tokens_decoder": {
            str(n): {"content": signs.get(n, f"<|extra_{n}|>"), **plain} for n in range(151643, 151676)
        },
    },
)

# ------------------------------------------------ the part that turns sound into codes and back
mimi = {
    "hidden_size": 32,
    "num_filters": 4,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "intermediate_size": 64,
    "head_dim": 8,
    "codebook_dim": 32,
    "vector_quantization_hidden_dimension": 32,
    "num_quantizers": 32,
    "upsample_groups": 32,
}
back = {
    "codebook_dim": 32,
    "hidden_size": 64,
    "latent_dim": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "decoder_dim": 64,
}
codec = Qwen3TTSTokenizerV2Model(Qwen3TTSTokenizerV2Config(encoder_config=mimi, decoder_config=back))
codec.save_pretrained(folder / "speech_tokenizer")
write(
    "speech_tokenizer/preprocessor_config.json",
    {
        "feature_extractor_type": "EncodecFeatureExtractor",
        "feature_size": 1,
        "sampling_rate": 24000,
        "padding_value": 0.0,
        "padding_side": "right",
        "return_attention_mask": True,
    },
)
