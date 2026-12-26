"""Frozen local Qwen3-VL with a constrained set_waypoints call."""
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .tool import markers, decode, set_waypoints, endpoint

REPO = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
DEFAULT = Path(__file__).resolve().parents[4] / "models/vlm" / REPO.split("/")[-1]


def install(directory=DEFAULT):
    from huggingface_hub import snapshot_download
    return snapshot_download(REPO, revision=REVISION, local_dir=directory,
                             allow_patterns=["*.json", "*.txt", "*.safetensors"])


def annotate(frame, pixels):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.fromarray(frame.rgb)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=15)
    for label, (u, v) in pixels.items():
        color = "#ffda32" if label == "G" else "#88faff"
        draw.ellipse((u-9, v-9, u+9, v+9), fill="#102535", outline=color, width=2)
        draw.text((u, v), label, font=font, anchor="mm", fill=color)
    return image


class Qwen:
    def __init__(self, directory=DEFAULT, device="cuda"):
        if not (directory/"model.safetensors").is_file():
            raise FileNotFoundError(f"Missing weights in {directory}. Run vision2flight-vlm install")
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from transformers import AutoImageProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --device cpu for the benchmark.")
        self.torch = torch
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            directory, local_files_only=True, use_safetensors=True,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa").to(device).eval()
        self.ids = {c: self.tokenizer.convert_tokens_to_ids(c) for c in "ABCDEFGHIJ1234567890"}

    def arguments(self, image, prompt, labels, count):
        """Decode only legal letters and digits, using the original LM head rows."""
        torch = self.torch
        with torch.inference_mode():
            inputs = self.processor(images=image, return_tensors="pt")
            patches = int(inputs.image_grid_thw.prod()) // self.processor.merge_size**2
            vision = "<|vision_start|>" + "<|image_pad|>"*patches + "<|vision_end|>"
            text = (f"<|im_start|>user\n{vision}{prompt}<|im_end|>\n"
                    "<|im_start|>assistant\n")
            ids = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
            types = (ids == self.model.config.image_token_id).int()
            batch = dict(input_ids=ids.to(self.device), mm_token_type_ids=types.to(self.device),
                         **inputs.to(self.device))
            # Require increasing requested distances. The actual path may
            # still be clipped or rejected by the depth check.
            bands = {1: ["1234567890"], 2: ["345", "67890"], 3: ["123", "456", "7890"]}
            choices = []
            for symbols in (s for band in bands[count] for s in (labels, band)):
                tokens = torch.tensor([self.ids[c] for c in symbols], device=self.device)
                choices.append((tokens, self.model.lm_head.weight.index_select(0, tokens)))
            generated = []
            for tokens, rows in choices:
                out = self.model.model(**batch, use_cache=True, return_dict=True)
                scores = rows @ out.last_hidden_state[0, -1]
                token = tokens.index_select(0, scores.argmax().view(1))
                generated.append(token)
                batch = dict(input_ids=token.view(1, 1), cache=out.cache)
            return self.tokenizer.decode(torch.cat(generated).tolist())

    def plan(self, frame, goal, task, count=2):
        if count not in (1, 2, 3):
            raise ValueError("Choose one to three waypoints")
        start = perf_counter()
        pixels = markers(frame, goal)
        # Select a cone of candidate rays toward the goal. Discount occluded
        # directions, leaving the VLM to choose from the remaining markers.
        direction = goal-frame.eye
        direction = direction/max(np.linalg.norm(direction), .01)
        scores = {}
        for label, pixel in pixels.items():
            ray = frame.ray(pixel)
            z = frame.depth[int(pixel[1]), int(pixel[0])]
            if np.isfinite(z) and z > .45:
                # Reject directions whose center pixel looks clear but whose
                # swept volume would graze the edge of a nearby obstacle.
                if not frame.accepts(frame.origin, endpoint(frame, pixel, 3)):
                    continue
                room = min(1., (z-.28)*np.linalg.norm(ray)/2.)
                scores[label] = direction @ ray/np.linalg.norm(ray) + .55*room
        if not scores:
            return np.array([frame.origin]), "hold", 1000*(perf_counter()-start)
        best = max(scores.values())
        pixels = {k: pixels[k] for k, score in scores.items() if score >= best-.11}
        delta = (goal-frame.eye) @ frame.rotation
        ranges = " ".join(f"{key}:{frame.depth[int(y), int(x)]:.1f}"
                          for key, (x, y) in pixels.items())
        prompt = (
            f"Pilot a drone. {task}\n"
            f"Next target relative to camera (right, up, forward) in metres: "
            f"{delta[0]:.1f},{delta[1]:.1f},{-delta[2]:.1f}. "
            "G marks the target when in view. Aim through G if clear. Avoid walls. "
            f"Depth in metres: {ranges}.\n"
            f"Call set_waypoints with {count} consecutive marker-digit pairs. "
            "Each digit is absolute distance from this camera in 0.25 m units (0 means 10). "
            f"Choose from {','.join(pixels)}. Return only the pairs, without spaces."
        )
        code = self.arguments(annotate(frame, pixels), prompt, pixels, count)
        args = decode(code, pixels)
        path = set_waypoints(frame, args)
        return path, code, 1000*(perf_counter()-start)
