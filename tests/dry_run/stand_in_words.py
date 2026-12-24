"""A ComfyUI node that takes the place of the 9 GB text reader (Gemma) in the dry run."""

import torch


class StandInWords:
    RETURN_TYPES, FUNCTION, CATEGORY = ("CONDITIONING",), "go", "dry run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"multiline": True})}}

    def go(self, text):
        # the shape and the flag that the real reader hands to LTX 2.3
        return ([[torch.randn(1, 40, 512), {"pooled_output": None, "unprocessed_ltxav_embeds": True}]],)


NODE_CLASS_MAPPINGS = {"StandInWords": StandInWords}
