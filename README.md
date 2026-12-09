# ComfyUI-MLX-Audio

Native Apple Silicon (Metal / MLX) voice cloning, text-to-speech, full-song music generation, and two-track audio mixing inside ComfyUI — powered by [`mlx-audio`](https://github.com/Blaizzy/mlx-audio).

## Nodes

### `MLX Voice Clone / TTS` (`MLXVoiceClone`)
Switchable dropdown for native Apple Metal TTS and zero-shot voice cloning:
- **Qwen3-TTS 1.7B Base (8-bit MLX)** (`mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit`) — ICL voice cloning with `ref_audio` + `ref_text` (or speaker-embedding clone with `ref_audio` only), 24 kHz.
- **VoxCPM 2 (8-bit MLX, 48kHz)** (`mlx-community/VoxCPM2-8bit`) — native 48 kHz studio quality; supports reference cloning (`ref_audio`), continuation cloning (`ref_audio` + `ref_text`), and voice design via `instruct`.
- **OmniVoice (Local MLX)** — loads local `models/omnivoice/k2-fsa--OmniVoice` (600+ languages), supports voice cloning (`ref_audio`) and style `instruct`.
- Supports any compatible `mlx-audio` HuggingFace repo or local folder under `models/` via `custom_model`.
- `unload_after=True` (default) frees MLX Metal cache after each run so video/image nodes have full unified memory.

### `MLX Music Generate (MiniMax 3)` (`MLXMusicGenerate`)
- Runs **MiniMax Music 3 (8-bit MLX)** (`mlx-community/MiniMax-Music3-8bit`) natively on Apple Metal.
- Generates 44.1 kHz stereo music from 5s up to 360s.
- Use `[instrumental]` in `lyrics` for instrumental tracks, or `[Verse]` / `[Chorus]` section tags for vocals.

### `Audio Mix (Two Tracks)` (`MLXAudioMix`)
- Mixes any two ComfyUI `AUDIO` tracks (e.g., cloned voiceover + generated music, or two songs).
- Independent dB gains (`gain_a_db`, `gain_b_db`), Track B start offset (`offset_b_seconds`), automatic resampling and mono-to-stereo matching, length/loop modes (`longest`, `match_a`, `shortest`, `loop_b_to_a`), and anti-clip peak normalization.

## Requirements

- Apple Silicon Mac (M1 / M2 / M3 / M4 series) with macOS Metal support
- ComfyUI with V3 node support (`comfy_api.latest`)
- Python packages:

```bash
pip install -r requirements.txt
```

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/vamanetta/comfyui-mlx-audio.git
pip install -r comfyui-mlx-audio/requirements.txt
```

Restart ComfyUI. Ready-to-use workflows are included in `example_workflows/`.
