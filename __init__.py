"""ComfyUI-MLX-Audio: Native Apple Silicon MLX voice cloning, music generation, and audio mixing."""

from __future__ import annotations

import gc
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import comfy.audio
import folder_paths
import numpy as np
import soundfile as sf
import torch
from comfy_api.latest import ComfyExtension, IO
from typing_extensions import override

_VOICE_MODELS = {
    "Qwen3-TTS 1.7B Base (8-bit MLX)": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
    "VoxCPM 2 (8-bit MLX, 48kHz)": "mlx-community/VoxCPM2-8bit",
    "OmniVoice (Local MLX)": "local:omnivoice/k2-fsa--OmniVoice",
}

_MUSIC_MODELS = {
    "MiniMax Music 3 (8-bit MLX)": "mlx-community/MiniMax-Music3-8bit",
}

_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _resolve_model_target(selection: str, mapping: dict[str, str], custom_model: str = "") -> str:
    custom = (custom_model or "").strip()
    if custom:
        candidate = Path(custom)
        if candidate.is_absolute() or custom.startswith((".", "~", "/")):
            models_root = Path(os.path.abspath(folder_paths.models_dir))
            abs_candidate = Path(os.path.abspath(candidate.expanduser()))
            if not abs_candidate.is_relative_to(models_root):
                raise ValueError(f"Local custom_model path must stay inside {models_root}")
            return str(abs_candidate)
        return custom

    target = mapping[selection]
    if target.startswith("local:"):
        rel = target[len("local:") :]
        models_root = Path(os.path.abspath(folder_paths.models_dir))
        local_path = Path(os.path.abspath(models_root / rel))
        if not local_path.is_relative_to(models_root):
            raise ValueError(f"Invalid model path: {rel}")
        if not local_path.exists():
            raise FileNotFoundError(f"Local MLX model directory not found: {local_path}")
        return str(local_path)
    return target


def _unload_cached_models() -> None:
    if not _MODEL_CACHE:
        return
    _MODEL_CACHE.clear()
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def _load_mlx_model(category: str, model_id: str) -> Any:
    key = (category, model_id)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    _unload_cached_models()
    if category == "tts":
        from mlx_audio.tts.utils import load_model
    elif category == "music":
        from mlx_audio.music.utils import load_model
    else:
        raise ValueError(f"Unknown MLX audio category: {category}")

    model = load_model(model_id)
    _MODEL_CACHE[key] = model
    return model


def _write_comfy_audio_to_temp_wav(audio: dict[str, Any]) -> str:
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    if waveform.ndim == 3:
        waveform = waveform[0]
    if waveform.ndim == 2:
        mono = waveform.mean(dim=0)
    else:
        mono = waveform
    samples = mono.detach().cpu().to(torch.float32).numpy()

    fd, path = tempfile.mkstemp(prefix="comfy_mlx_ref_", suffix=".wav")
    os.close(fd)
    sf.write(path, samples, sample_rate, subtype="FLOAT")
    return path


def _numpy_audio_to_comfy(arr: np.ndarray, sample_rate: int) -> dict[str, Any]:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).unsqueeze(0)
    elif arr.ndim == 2:
        # mlx-audio music/stereo outputs (samples, channels)
        if arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]:
            arr = arr.T
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)
    else:
        raise ValueError(f"Unexpected audio array shape from MLX model: {arr.shape}")
    return {"waveform": tensor, "sample_rate": int(sample_rate)}


class MLXVoiceClone(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXVoiceClone",
            display_name="MLX Voice Clone / TTS",
            category="audio/mlx",
            description="Native Apple Silicon MLX voice cloning and TTS (Qwen3-TTS 1.7B, VoxCPM 2 48kHz, OmniVoice).",
            inputs=[
                IO.Combo.Input(
                    "model",
                    options=list(_VOICE_MODELS.keys()),
                    default="Qwen3-TTS 1.7B Base (8-bit MLX)",
                ),
                IO.String.Input(
                    "text",
                    multiline=True,
                    default="Hello! This is a cloned voice running natively on Apple Silicon Metal.",
                ),
                IO.Audio.Input("ref_audio", optional=True),
                IO.String.Input(
                    "ref_text",
                    multiline=True,
                    default="",
                    optional=True,
                    tooltip="Transcript of ref_audio (recommended for Qwen3-TTS ICL mode, OmniVoice, and VoxCPM 2 continuation).",
                ),
                IO.String.Input(
                    "instruct",
                    multiline=False,
                    default="",
                    optional=True,
                    tooltip="Voice description or style cue (VoxCPM 2 voice design or OmniVoice instruct).",
                ),
                IO.String.Input(
                    "language",
                    default="auto",
                    optional=True,
                    tooltip="Language code (auto, english, chinese, japanese, etc.).",
                ),
                IO.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF, control_after_generate=True),
                IO.Int.Input(
                    "steps",
                    default=0,
                    min=0,
                    max=64,
                    tooltip="Diffusion steps (0 = model default: 10 for VoxCPM 2, 32 for OmniVoice; ignored by Qwen3-TTS).",
                ),
                IO.Float.Input(
                    "cfg",
                    default=2.0,
                    min=1.0,
                    max=10.0,
                    step=0.1,
                    tooltip="Guidance scale for VoxCPM 2 / OmniVoice.",
                ),
                IO.Float.Input(
                    "temperature",
                    default=0.9,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Sampling temperature for Qwen3-TTS.",
                ),
                IO.Boolean.Input(
                    "unload_after",
                    default=True,
                    tooltip="Unload MLX model from Metal memory after generation.",
                ),
                IO.String.Input(
                    "custom_model",
                    default="",
                    optional=True,
                    tooltip="Optional HuggingFace repo ID or local path inside models/.",
                ),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(
        cls,
        model: str,
        text: str,
        seed: int,
        steps: int,
        cfg: float,
        temperature: float,
        unload_after: bool,
        ref_audio: dict[str, Any] | None = None,
        ref_text: str = "",
        instruct: str = "",
        language: str = "auto",
        custom_model: str = "",
    ) -> IO.NodeOutput:
        import mlx.core as mx

        if not text or not text.strip():
            raise ValueError("MLXVoiceClone requires non-empty text.")

        target = _resolve_model_target(model, _VOICE_MODELS, custom_model)
        tts_model = _load_mlx_model("tts", target)
        model_type = str(
            getattr(tts_model, "model_type", "")
            or getattr(getattr(tts_model, "config", None), "model_type", "")
        ).lower()

        mx.random.seed(int(seed))
        np.random.seed(int(seed) % (2**32))

        ref_path = _write_comfy_audio_to_temp_wav(ref_audio) if ref_audio is not None else None
        clean_ref_text = (ref_text or "").strip() or None
        clean_instruct = (instruct or "").strip() or None
        clean_lang = (language or "auto").strip() or "auto"

        try:
            if "omnivoice" in model_type:
                lang_arg = "None" if clean_lang.lower() in ("auto", "none") else clean_lang
                inst_arg = clean_instruct if clean_instruct is not None else "None"
                num_steps = steps if steps > 0 else 32
                results = tts_model.generate(
                    text=text.strip(),
                    language=lang_arg,
                    instruct=inst_arg,
                    ref_audio=ref_path,
                    ref_text=clean_ref_text,
                    num_steps=num_steps,
                    guidance_scale=cfg,
                )
            elif "voxcpm2" in model_type:
                num_steps = steps if steps > 0 else 10
                gen_kwargs: dict[str, Any] = {
                    "text": text.strip(),
                    "instruct": clean_instruct,
                    "inference_timesteps": num_steps,
                    "cfg_value": cfg,
                }
                if ref_path is not None and clean_ref_text is not None:
                    gen_kwargs["prompt_audio"] = ref_path
                    gen_kwargs["prompt_text"] = clean_ref_text
                elif ref_path is not None:
                    gen_kwargs["ref_audio"] = ref_path
                results = tts_model.generate(**gen_kwargs)
            else:
                gen_kwargs = {
                    "text": text.strip(),
                    "lang_code": clean_lang,
                    "ref_audio": ref_path,
                    "ref_text": clean_ref_text,
                    "instruct": clean_instruct,
                }
                if temperature > 0.0:
                    gen_kwargs["temperature"] = temperature
                results = tts_model.generate(**gen_kwargs)

            chunks: list[np.ndarray] = []
            sample_rate = int(getattr(tts_model, "sample_rate", 24000))
            for result in results:
                mx.eval(result.audio)
                chunks.append(np.asarray(result.audio, dtype=np.float32))
                sample_rate = int(result.sample_rate)

            if not chunks:
                raise RuntimeError(f"MLXVoiceClone ({target}) produced no audio.")

            audio_np = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
            comfy_audio = _numpy_audio_to_comfy(audio_np, sample_rate)
        finally:
            if ref_path is not None and os.path.exists(ref_path):
                os.unlink(ref_path)
            if unload_after:
                _unload_cached_models()
            else:
                mx.clear_cache()

        return IO.NodeOutput(comfy_audio)


class MLXMusicGenerate(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXMusicGenerate",
            display_name="MLX Music Generate (MiniMax 3)",
            category="audio/mlx",
            description="Native Apple Silicon MLX full-song music generation (MiniMax Music 3).",
            inputs=[
                IO.Combo.Input(
                    "model",
                    options=list(_MUSIC_MODELS.keys()),
                    default="MiniMax Music 3 (8-bit MLX)",
                ),
                IO.String.Input(
                    "caption",
                    multiline=True,
                    default="Upbeat synthwave track with warm analog pads, punchy electronic drums, driving bassline, 118 BPM",
                ),
                IO.String.Input(
                    "lyrics",
                    multiline=True,
                    default="[instrumental]",
                    tooltip="Song lyrics with section markers like [Verse], [Chorus], or [instrumental] for instrumental tracks.",
                ),
                IO.Float.Input("duration", default=30.0, min=5.0, max=360.0, step=1.0),
                IO.Int.Input("steps", default=30, min=1, max=30),
                IO.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF, control_after_generate=True),
                IO.Boolean.Input(
                    "unload_after",
                    default=True,
                    tooltip="Unload MLX model from Metal memory after generation.",
                ),
                IO.String.Input(
                    "custom_model",
                    default="",
                    optional=True,
                    tooltip="Optional HuggingFace repo ID or local path inside models/.",
                ),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(
        cls,
        model: str,
        caption: str,
        lyrics: str,
        duration: float,
        steps: int,
        seed: int,
        unload_after: bool,
        custom_model: str = "",
    ) -> IO.NodeOutput:
        import mlx.core as mx

        if not caption or not caption.strip():
            raise ValueError("MLXMusicGenerate requires a non-empty music caption.")

        target = _resolve_model_target(model, _MUSIC_MODELS, custom_model)
        music_model = _load_mlx_model("music", target)
        clean_lyrics = (lyrics or "").strip() or "[instrumental]"

        try:
            chunks: list[np.ndarray] = []
            sample_rate = int(getattr(music_model, "sample_rate", 32000))
            for result in music_model.generate(
                text=caption.strip(),
                lyrics=clean_lyrics,
                duration=float(duration),
                steps=int(steps),
                seed=int(seed),
            ):
                mx.eval(result.audio)
                chunks.append(np.asarray(result.audio, dtype=np.float32))
                sample_rate = int(result.sample_rate)

            if not chunks:
                raise RuntimeError(f"MLXMusicGenerate ({target}) produced no audio.")

            audio_np = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
            comfy_audio = _numpy_audio_to_comfy(audio_np, sample_rate)
        finally:
            if unload_after:
                _unload_cached_models()
            else:
                mx.clear_cache()

        return IO.NodeOutput(comfy_audio)


class MLXAudioMix(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXAudioMix",
            display_name="Audio Mix (Two Tracks)",
            category="audio/mlx",
            description="Mix two audio tracks with independent dB gain, track B start offset, length/loop mode, and anti-clip normalization.",
            inputs=[
                IO.Audio.Input("audio_a"),
                IO.Audio.Input("audio_b"),
                IO.Float.Input("gain_a_db", default=0.0, min=-60.0, max=24.0, step=0.5),
                IO.Float.Input("gain_b_db", default=-6.0, min=-60.0, max=24.0, step=0.5),
                IO.Float.Input(
                    "offset_b_seconds",
                    default=0.0,
                    min=0.0,
                    max=600.0,
                    step=0.1,
                    tooltip="Delay track B start time in seconds.",
                ),
                IO.Combo.Input(
                    "length_mode",
                    options=["longest", "match_a", "shortest", "loop_b_to_a"],
                    default="longest",
                ),
                IO.Boolean.Input(
                    "normalize",
                    default=True,
                    tooltip="Scale down mix if peak exceeds 0.95 to prevent clipping.",
                ),
            ],
            outputs=[IO.Audio.Output()],
        )

    @classmethod
    def execute(
        cls,
        audio_a: dict[str, Any],
        audio_b: dict[str, Any],
        gain_a_db: float,
        gain_b_db: float,
        offset_b_seconds: float,
        length_mode: str,
        normalize: bool,
    ) -> IO.NodeOutput:
        wav_a = audio_a["waveform"].to(torch.float32)
        wav_b = audio_b["waveform"].to(torch.float32)
        sr_a = int(audio_a["sample_rate"])
        sr_b = int(audio_b["sample_rate"])

        target_sr = max(sr_a, sr_b)
        if sr_a != target_sr:
            wav_a = comfy.audio.resample(wav_a, sr_a, target_sr)
        if sr_b != target_sr:
            wav_b = comfy.audio.resample(wav_b, sr_b, target_sr)

        if wav_b.device != wav_a.device:
            wav_b = wav_b.to(wav_a.device)

        # Match batch and channel counts (expand mono to stereo when mixing mono + stereo)
        batch = max(wav_a.shape[0], wav_b.shape[0])
        if wav_a.shape[0] == 1 and batch > 1:
            wav_a = wav_a.expand(batch, -1, -1)
        if wav_b.shape[0] == 1 and batch > 1:
            wav_b = wav_b.expand(batch, -1, -1)

        channels = max(wav_a.shape[1], wav_b.shape[1])
        if wav_a.shape[1] == 1 and channels > 1:
            wav_a = wav_a.expand(-1, channels, -1)
        if wav_b.shape[1] == 1 and channels > 1:
            wav_b = wav_b.expand(-1, channels, -1)

        wav_a = wav_a * (10.0 ** (gain_a_db / 20.0))
        wav_b = wav_b * (10.0 ** (gain_b_db / 20.0))

        len_a = wav_a.shape[-1]
        len_b = wav_b.shape[-1]
        offset_samples = max(0, int(round(offset_b_seconds * target_sr)))

        if length_mode == "match_a":
            out_len = len_a
        elif length_mode == "loop_b_to_a":
            out_len = len_a
            if len_b > 0 and offset_samples < out_len:
                needed = out_len - offset_samples
                repeats = math.ceil(needed / len_b)
                wav_b = wav_b.repeat(1, 1, repeats)[..., :needed]
                len_b = wav_b.shape[-1]
        elif length_mode == "shortest":
            out_len = min(len_a, offset_samples + len_b)
        else:
            out_len = max(len_a, offset_samples + len_b)

        mixed = torch.zeros((batch, channels, out_len), dtype=torch.float32, device=wav_a.device)
        copy_a = min(len_a, out_len)
        if copy_a > 0:
            mixed[..., :copy_a] += wav_a[..., :copy_a]

        if offset_samples < out_len and len_b > 0:
            copy_b = min(len_b, out_len - offset_samples)
            mixed[..., offset_samples : offset_samples + copy_b] += wav_b[..., :copy_b]

        if normalize:
            peak = float(mixed.abs().max().item()) if mixed.numel() > 0 else 0.0
            if peak > 0.95:
                mixed = mixed * (0.95 / peak)

        return IO.NodeOutput({"waveform": mixed, "sample_rate": target_sr})


class MLXAudioExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [MLXVoiceClone, MLXMusicGenerate, MLXAudioMix]


async def comfy_entrypoint() -> MLXAudioExtension:
    return MLXAudioExtension()
