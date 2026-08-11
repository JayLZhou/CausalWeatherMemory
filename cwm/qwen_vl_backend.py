from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence


class OfficialQwenVLBackend:
    """Lazy adapter around WeatherSyn's existing Qwen-VL loading utilities.

    Heavy dependencies are imported only when this backend is instantiated, so the
    causal memory and its tests remain dependency-free.
    """

    def __init__(
        self,
        weathersyn_qwen_root: str | Path,
        model_path: str,
        model_base: str | None = None,
        device: str = "cuda",
        load_4bit: bool = False,
        load_8bit: bool = False,
        use_flash_attention: bool = True,
        temperature: float = 0.2,
        max_new_tokens: int = 700,
    ) -> None:
        root = Path(weathersyn_qwen_root).resolve()
        if not (root / "src" / "utils.py").is_file():
            raise FileNotFoundError(f"not a WeatherSyn Qwen root: {root}")
        sys.path.insert(0, str(root))
        try:
            from qwen_vl_utils import process_vision_info
            from src.utils import (
                disable_torch_init,
                get_model_name_from_path,
                load_pretrained_model,
            )
        except ImportError as exc:
            raise RuntimeError(
                "WeatherSyn Qwen dependencies are unavailable; install its environment first"
            ) from exc

        disable_torch_init()
        model_name = get_model_name_from_path(model_path)
        self.processor, self.model = load_pretrained_model(
            model_path=model_path,
            model_base=model_base,
            model_name=model_name,
            device_map=device,
            device=device,
            load_4bit=load_4bit,
            load_8bit=load_8bit,
            use_flash_attn=use_flash_attention,
        )
        self.processor.tokenizer.padding_side = "left"
        self.process_vision_info = process_vision_info
        self.device = device
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def generate(self, prompt: str, image_paths: Sequence[str], stage: str) -> str:
        content = [{"type": "image", "image": str(path)} for path in image_paths]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = self.process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        generated = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
        )
        trimmed = generated[:, inputs.input_ids.shape[1] :]
        return self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
