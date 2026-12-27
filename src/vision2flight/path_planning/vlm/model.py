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

    def _inputs(self, image, prompt, prefix=""):
        inputs = self.processor(images=image, return_tensors="pt")
        patches = int(inputs.image_grid_thw.prod()) // self.processor.merge_size**2
        vision = "<|vision_start|>" + "<|image_pad|>"*patches + "<|vision_end|>"
        text = (f"<|im_start|>user\n{vision}{prompt}<|im_end|>\n"
                "<|im_start|>assistant\n" + prefix)
        ids = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
        types = (ids == self.model.config.image_token_id).int()
        batch = dict(input_ids=ids.to(self.device), mm_token_type_ids=types.to(self.device),
                     **inputs.to(self.device))
        return batch

    def arguments(self, image, prompt, labels, count):
        """Decode only legal letters and digits, using the original LM head rows."""
        torch = self.torch
        with torch.inference_mode():
            batch = self._inputs(image, prompt)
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

    def _choice(self, batch, options, suffix=""):
        """Greedy single-token choice followed by fixed syntax on the same cache."""
        torch = self.torch
        out = self.model.model(**batch, use_cache=True, return_dict=True)
        tokens = [self.tokenizer.convert_tokens_to_ids(opt) for opt in options]
        rows = self.model.lm_head.weight[tokens]
        index = int((rows @ out.last_hidden_state[0, -1]).argmax())
        ids = [tokens[index], *self.tokenizer.encode(suffix, add_special_tokens=False)]
        batch.clear()
        batch.update(input_ids=torch.tensor([ids], device=self.device), cache=out.cache)
        return options[index]

    def ring_order(self, frame, task, count_limit=3):
        from ...simulation.rings import COLORS
        colors = list(COLORS)[:count_limit]
        prompt = ("Extract the requested ring colors in the exact order of the instruction. "
                  "Translate German colors (rot=red, grün=green, blau=blue) to English. Count only requested rings. "
                  f"Available colors: {colors}. "
                  "Format: Count=N Colors=comma-separated list. "
                  f"Instruction: {task}")
        with self.torch.inference_mode():
            batch = self._inputs(frame.rgb, prompt, "Count=")
            count = int(self._choice(batch, "12345"[:count_limit], " Colors="))
            order = []
            for _ in range(count):
                options = [c for c in colors if c not in order]
                order.append(self._choice(batch, options, ","))
            return tuple(order)

    def _verify(self, batch, draft, choices):
        """Verify all draft digits causally. Only accept an exact greedy match."""
        torch = self.torch
        offset = batch["input_ids"].shape[1] - 1
        ids = self.tokenizer.encode(draft, add_special_tokens=False)
        digits = [self.ids[c] for c in "0123456789"]
        positions = [offset+i for i, token in enumerate(ids) if token in digits]
        if len(positions) != len(choices):
            return False
        extra = torch.tensor([ids], device=self.device)
        inputs = dict(batch)
        inputs["input_ids"] = torch.cat((batch["input_ids"], extra), dim=1)
        types = batch["mm_token_type_ids"]
        inputs["mm_token_type_ids"] = torch.cat((types, torch.zeros_like(extra, dtype=types.dtype)), dim=1)
        out = self.model.model(**inputs, use_cache=False, return_dict=True)
        scores = out.last_hidden_state[0, positions] @ self.model.lm_head.weight[digits].T
        scores[0::7, 4:] = -torch.inf
        scores[3::7, 3:] = -torch.inf
        scores[6::7, 0] = -torch.inf
        return scores.argmax(dim=1).tolist() == choices

    def plan_rings(self, frame, color):
        start = perf_counter()
        prompt = (
            f"Front camera 320x240 pixels. Visible rim measurements: {frame.measurements()}. "
            f"Fly straight through the {color} ring only. "
            "Output four [x=000,y=000,d=0] waypoints. d is increasing absolute distance "
            "in metres from this camera. Example for a center at x=123,y=146: "
            "[x=123,y=146,d=1],[x=123,y=146,d=2],[x=123,y=146,d=3],[x=123,y=146,d=4]. "
            f"For all four points copy the x,y pixel of the {color} ring."
        )
        with self.torch.inference_mode():
            batch = self._inputs(frame.rgb, prompt, "[x=")
            if color in frame.rims:
                x, y, _ = frame.rims[color]
                draft = "],".join(f"[x={x:03},y={y:03},d={d}" for d in range(1, 5))[3:]
                if self._verify(batch, draft, [int(c) for c in draft if c.isdigit()]):
                    return [(x, y, d) for d in range(1, 5)], 1000*(perf_counter()-start)

            digits = "0123456789"
            points = []

            def coordinate(first, suffix):
                return int(self._choice(batch, first) + self._choice(batch, digits)
                           + self._choice(batch, digits, suffix))

            for _ in range(4):
                x = coordinate("0123", ",y=")
                y = coordinate("012", ",d=")
                d = int(self._choice(batch, "123456789", "],[x="))
                points.append((x, y, d))
        return points, 1000*(perf_counter()-start)
