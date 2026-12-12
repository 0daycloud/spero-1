<p align="center">
  <img src="./figures/hero_spero_1.png" alt="Spero-1 1.7B English TTS" width="100%">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.08475">Paper</a> &nbsp;|&nbsp;
  <a href="#cite-spero-1">BibTeX</a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/cloud0day3/spero-1">Hugging Face Weights</a> &nbsp;|&nbsp;
  <a href="https://spero.audio">Playground &amp; API</a> &nbsp;|&nbsp;
  <a href="#1-quickstart">Quickstart</a> &nbsp;|&nbsp;
  <a href="#2-openai-compatible-local-server">Local Server</a> &nbsp;|&nbsp;
  <a href="#3-architecture--acoustics">Architecture</a> &nbsp;|&nbsp;
  <a href="#4-evaluations--speed">Benchmarks</a> &nbsp;|&nbsp;
  <a href="./LICENSE">Apache-2.0</a>
</p>

**Spero-1** is an open-weight (**Apache-2.0**) English text-to-speech model and serving engine built by **PatientDesk AI / Spero Voice Lab**, ranked **#1 on Design Arena**.

Weights (`462 MB` FP32 `.safetensors` adapters + 2048-d speaker tags) are hosted on Hugging Face at [**`cloud0day3/spero-1`**](https://huggingface.co/cloud0day3/spero-1) and download automatically on first run. This repository contains the complete standalone `spero_tts` inference engine: lossless BF16 Triton single-graph decoding, pointer-safe zero-VRAM voice switching, heterogeneous 6-stream sampling, in-batch written-to-spoken text normalisation, batched parallel Whisper + wav2vec2 `D-sel` defect gating, zero-MOS physical prosody reranking, ~152 ms causal streaming, and a drop-in OpenAI-compatible local server.

<table>
  <tbody>
    <tr>
      <td style="background-color:rgba(128,128,128,0.08);font-weight:600;white-space:nowrap">Base Backbone</td>
      <td><a href="https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base"><code>Qwen/Qwen3-TTS-12Hz-1.7B-Base</code></a> (Apache-2.0 · 12.5 Hz · 24 kHz)</td>
      <td style="background-color:rgba(128,128,128,0.08);font-weight:600;white-space:nowrap">Voices</td>
      <td>
        <span style="padding:2px 8px;border-radius:2px;background-color:rgba(18,52,246,0.18);font-weight:600;font-size:12px">spero-f1</span> (DPO) &nbsp;
        <span style="padding:2px 8px;border-radius:2px;background-color:rgba(128,128,128,0.20);font-weight:600;font-size:12px">spero-m1</span> (GRPO)
      </td>
    </tr>
    <tr>
      <td style="background-color:rgba(128,128,128,0.08);font-weight:600;white-space:nowrap">Weights (HF)</td>
      <td><a href="https://huggingface.co/cloud0day3/spero-1"><code>cloud0day3/spero-1</code></a> (<code>462 MB</code> FP32 <code>.safetensors</code>, SHA-256 verified)</td>
      <td style="background-color:rgba(128,128,128,0.08);font-weight:600;white-space:nowrap">Speed</td>
      <td><code>152 ms</code> streaming TTFA · <code>2.85–3.74×</code> RT full 6-take (Blackwell)</td>
    </tr>
    <tr>
      <td style="background-color:rgba(128,128,128,0.08);font-weight:600;white-space:nowrap">Audio Demos</td>
      <td><a href="https://huggingface.co/cloud0day3/spero-1#1-listen">8 lossless 24 kHz WAV samples on Hugging Face</a></td>
      <td style="background-color:rgba(128,128,128,0.08);font-weight:600;white-space:nowrap">Hosted API</td>
      <td><a href="https://spero.audio">spero.audio</a> · <code>$20 / 1M chars</code> (OpenAI SDK compatible)</td>
    </tr>
  </tbody>
</table>

---

## 1. Quickstart

### Install

```bash
pip install git+https://github.com/0daycloud/spero-1.git
```

Or install the pre-built wheel directly from Hugging Face:

```bash
pip install https://huggingface.co/cloud0day3/spero-1/resolve/main/spero_tts-1.0.0-py3-none-any.whl
```

### Python API

```python
from spero_tts import SperoTTS

# Default quality="best": exact #1 Design Arena pipeline
# (6-stream BF16 Triton decode + in-batch Slot-5 normaliser + D-sel + zero-MOS prosody rerank)
with SperoTTS() as tts:
    speech = tts.say(
        "Your total is $142.50, scheduled for Nov. 12th at 3:15 PM in Apt. 4B.",
        voice="spero-f1",
        path="appointment.wav",
    )

    # Instant CUDA-graph-safe voice switch (0.00 GB extra VRAM)
    male = tts.say("No problem at all. We can move your delivery to Thursday morning.", voice="spero-m1")
    male.save("delivery.wav")

    # Low-latency causal streaming (~152 ms TTFA on GPU)
    for chunk in tts.stream("Let me pull up your reservation right now.", voice="spero-f1"):
        play(chunk)  # float32 numpy array @ 24000 Hz
```

<details>
<summary><strong>Fast single-take mode (8–12 GB VRAM, no ASR judges)</strong></summary>

```python
from spero_tts import SperoTTS

with SperoTTS(quality="fast") as tts:
    speech = tts.say("Single-take synthesis on one GPU.", voice="spero-m1", normalize=True)
    speech.save("fast.wav")
```

</details>

<details>
<summary><strong>CLI &amp; written-to-spoken text normaliser</strong></summary>

```bash
spero-tts "Hello from Spero-1." -v spero-f1 -o hello.wav
spero-tts "Call at 3:15 PM for $42.50." -v spero-m1 --quality fast --normalize -o fast.wav
spero-tts --list-voices
spero-tts --normalize-only "$142.50 on Nov. 12th at 3:15 PM in Apt. 4B."
```

</details>

<details>
<summary><strong>Telephony &amp; custom sample rates (16 kHz / 8 kHz / PCM16 / G.711 mu-law)</strong></summary>

```python
speech_8k = tts.say("Your confirmation code is K9P-42.", voice="spero-f1", sample_rate=8000)
pcm_bytes = speech_8k.pcm16_bytes()
ulaw_bytes = speech_8k.ulaw_bytes()
```

</details>

**Hardware:**
- `quality="best"` (default, 6-stream Triton + `D-sel` Whisper `large-v3` + `wav2vec2`): **24 GB+ VRAM** (1x RTX 4090 / L40S / A100 / RTX PRO 6000)
- `quality="fast"` (single-take Triton decode, no ASR judges): **8–12 GB VRAM**

---

## 2. OpenAI-Compatible Local Server

Run a drop-in local `/v1/audio/speech` server for LiveKit, Pipecat, Open WebUI, or the official OpenAI SDK:

```bash
pip install "spero-tts[server] @ git+https://github.com/0daycloud/spero-1.git"
python examples/openai_server.py --host 0.0.0.0 --port 8000 --quality best
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")
with client.audio.speech.with_streaming_response.create(
    model="spero-1",
    voice="spero-f1",
    input="Your total is $142.50, scheduled for Nov. 12th at 3:15 PM.",
    response_format="wav",
) as resp:
    resp.stream_to_file("out.wav")
```

See [`examples/quickstart.py`](./examples/quickstart.py), [`examples/stream_demo.py`](./examples/stream_demo.py), and [`examples/openai_server.py`](./examples/openai_server.py).

---

## 3. Architecture & Acoustics

<p align="center">
  <img src="./figures/fig1_architecture.png" alt="Spero-1 End-to-End Inference Pipeline" width="100%">
</p>

<p align="center">
  <img src="./figures/fig4_voice_acoustics.png" alt="Spero-1 24 kHz Spectrograms and F0 Pitch Contours" width="100%">
</p>

Key implementation files in [`src/spero_tts/`](./src/spero_tts/):
- [`src/spero_tts/renderer/fast_kernels.py`](./src/spero_tts/renderer/fast_kernels.py) & [`fast_loop.py`](./src/spero_tts/renderer/fast_loop.py): Lossless BF16 Triton single-graph decode (`B=6` & `B=1` combined graphs, fused QKV/MLP, QK-norm + RoPE + KV write, GPU-indexed decode attention).
- [`src/spero_tts/model.py`](./src/spero_tts/model.py): SHA-256-verified `.safetensors` loader, FP32→BF16 CPU-RAM in-place weight bank (`0.00 GB` extra VRAM across voice switches), and in-batch Slot-5 normalised candidate injection.
- [`src/spero_tts/judges/asr.py`](./src/spero_tts/judges/asr.py), [`defects.py`](./src/spero_tts/judges/defects.py), & [`prosody.py`](./src/spero_tts/judges/prosody.py): Batched parallel Whisper `large-v3` + `wav2vec2` CTC `D-sel` defect gate and Zero-MOS physical prosody reranker.
- [`src/spero_tts/text/normalise/`](./src/spero_tts/text/normalise/): Deterministic US English written-to-spoken text normaliser.
- [`src/spero_tts/renderer/stream_decode.py`](./src/spero_tts/renderer/stream_decode.py) & [`join.py`](./src/spero_tts/renderer/join.py): Causal ~152 ms `level2` streaming and followed-tail / `ride-3.3` / true-peak limiter joiner.

Runtime debug flags: `SPERO_FAST_TRITON=0` (standard PyTorch CUDA graphs) and `SPERO_DSEL_BATCH_WHISPER=0` (sequential Whisper).

---

## 4. Evaluations & Speed

<p align="center">
  <img src="./figures/fig2_rl_posttraining.png" alt="Spero-1 112-Prompt DPO and GRPO Post-Training Evaluation" width="100%">
</p>

<p align="center">
  <img src="./figures/fig3_latency_engine.png" alt="Spero-1 RTX PRO 6000 Blackwell Speedups and Streaming TTFA" width="100%">
</p>

<table>
  <thead>
    <tr>
      <th style="border-right:1px solid rgba(128,128,128,0.4)">Metric</th>
      <th style="text-align:center;border-right:1px solid rgba(128,128,128,0.4)">Spero-1 · <code>spero-f1</code></th>
      <th style="text-align:center;border-right:1px solid rgba(128,128,128,0.4)">Spero-1 · <code>spero-m1</code></th>
      <th style="text-align:center;font-weight:400">v0 Baseline (<code>f1</code> / <code>m1</code>)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="4" style="background-color:rgba(128,128,128,0.12);font-weight:600">Post-Training (112 Held-Out Prompts · Single-Pass Raw, Before Best-of-6)</td>
    </tr>
    <tr>
      <td style="border-right:1px solid rgba(128,128,128,0.4)">Hard Defect Rate ↓</td>
      <td style="text-align:center;border-right:1px solid rgba(128,128,128,0.4)"><span style="display:block;padding:2px 6px;border-radius:2px;background-color:rgba(18,52,246,0.16);font-weight:600">9.8% (−35%)</span></td>
      <td style="text-align:center;border-right:1px solid rgba(128,128,128,0.4)"><span style="display:block;padding:2px 6px;border-radius:2px;background-color:rgba(18,52,246,0.26);font-weight:600">7.1% (−47%)</span></td>
      <td style="text-align:center">15.2% / 13.4%</td>
    </tr>
    <tr>
      <td style="border-right:1px solid rgba(128,128,128,0.4)">Whisper WER ↓</td>
      <td style="text-align:center;border-right:1px solid rgba(128,128,128,0.4)"><span style="display:block;padding:2px 6px;border-radius:2px;background-color:rgba(18,52,246,0.26);font-weight:600">0.54% (−32%)</span></td>
      <td style="text-align:center;border-right:1px solid rgba(128,128,128,0.4)"><span style="display:block;padding:2px 6px;border-radius:2px;background-color:rgba(18,52,246,0.16);font-weight:600">0.96% (−36%)</span></td>
      <td style="text-align:center">0.80% / 1.51%</td>
    </tr>
    <tr>
      <td style="border-right:1px solid rgba(128,128,128,0.4)">Long-Passage Fade (<code>fall_db</code>) ↓</td>
      <td style="text-align:center;border-right:1px solid rgba(128,128,128,0.4)"><span style="display:block;padding:2px 6px;border-radius:2px;background-color:rgba(18,52,246,0.16);font-weight:600">6.33 dB (−39%)</span></td>
      <td style="text-align:center;border-right:1px solid rgba(128,128,128,0.4)"><span style="display:block;padding:2px 6px;border-radius:2px;background-color:rgba(18,52,246,0.26);font-weight:600">5.20 dB (−24%)</span></td>
      <td style="text-align:center">10.35 / 6.83 dB</td>
    </tr>
    <tr>
      <td style="border-right:1px solid rgba(128,128,128,0.4)">Severe Seam Steps (≥16 dB) ↓</td>
      <td style="text-align:center;border-right:1px solid rgba(128,128,128,0.4)"><span style="display:block;padding:2px 6px;border-radius:2px;background-color:rgba(18,52,246,0.26);font-weight:600">5.4% (−62%)</span></td>
      <td style="text-align:center;border-right:1px solid rgba(128,128,128,0.4)"><span style="display:block;padding:2px 6px;border-radius:2px;background-color:rgba(18,52,246,0.26);font-weight:600">5.4% (−54%)</span></td>
      <td style="text-align:center">14.3% / 11.6%</td>
    </tr>
    <tr>
      <td colspan="4" style="background-color:rgba(128,128,128,0.12);font-weight:600">Live Production Serving (RTX PRO 6000 Blackwell · Full Best-of-6 + Triton + Batched D-sel)</td>
    </tr>
    <tr>
      <td style="border-right:1px solid rgba(128,128,128,0.4)">24-Prompt Quality Gate<br><span style="font-size:11px;opacity:0.7">Hard defects / WER / Prosody</span></td>
      <td colspan="2" style="text-align:center;border-right:1px solid rgba(128,128,128,0.4)"><span style="display:block;padding:2px 6px;border-radius:2px;background-color:rgba(18,52,246,0.26);font-weight:600">0 / 24 (0.0%) · 2.18% WER · 0.9346 prosody · 2.42× faster</span></td>
      <td style="text-align:center">0 / 24 · 2.29% · 0.9266</td>
    </tr>
    <tr>
      <td style="border-right:1px solid rgba(128,128,128,0.4)">Short / Medium / Numbers Wall ↓</td>
      <td colspan="2" style="text-align:center;border-right:1px solid rgba(128,128,128,0.4)"><span style="display:block;padding:2px 6px;border-radius:2px;background-color:rgba(18,52,246,0.16);font-weight:600">1.33 s (1.83×) / 2.35 s (2.03×) / 2.21 s (3.23×)</span></td>
      <td style="text-align:center">2.44 s / 4.15 s / 7.14 s</td>
    </tr>
    <tr>
      <td style="border-right:1px solid rgba(128,128,128,0.4)">Streaming TTFA / Cold Load ↓</td>
      <td colspan="2" style="text-align:center;border-right:1px solid rgba(128,128,128,0.4)"><span style="display:block;padding:2px 6px;border-radius:2px;background-color:rgba(18,52,246,0.16);font-weight:600">152–157 ms TTFA · 21 s load (2 graphs)</span></td>
      <td style="text-align:center">- / 86 s (640 graphs)</td>
    </tr>
  </tbody>
</table>

---

## 5. Development, License & Citation

```bash
pytest      # fast standalone CPU suite (normaliser, D-sel thresholds, weight bank, engine, server)
ruff check  # lint
```

**Related open models from Spero Voice Lab:** [`cloud0day3/antalia-mini`](https://huggingface.co/cloud0day3/antalia-mini) (7.6M 48 kHz CPU Turkish TTS) · [`cloud0day3/kuroko`](https://huggingface.co/cloud0day3/kuroko) (14.9M #1 TurnBench turn-taking model)

**License:** **Apache-2.0** ([`LICENSE`](./LICENSE), [`NOTICE`](./NOTICE)). Weights live on Hugging Face at [`cloud0day3/spero-1`](https://huggingface.co/cloud0day3/spero-1); training code and training audio are not released.

### Cite Spero-1

[Paper](https://arxiv.org/abs/2612.08475) · [Research page](https://spero.audio/research/spero-1) · [Download BibTeX](https://spero.audio/research/spero-1/citation.bib)

The original public [inference code](https://github.com/0daycloud/spero-1/tree/49bab8e6a58e1cbc6d2b95ee8f1695563ec81cb7)
and [model files](https://huggingface.co/cloud0day3/spero-1/tree/3c4be12904574d401da66b390db6e621a98b35f6)
are pinned separately. To check the detector result in §4.2, [recalculate the share of flagged hours](https://huggingface.co/datasets/cloud0day3/emilia-yodas-tts-contamination#reproduce).

```bibtex
@misc{saygili2026spero1,
  title = {{Spero-1: An open-weight English text-to-speech system with zero-MOS post-training, defect-gated synthesis, and lossless Triton serving}},
  author = {Sezgin Saygili and Emre Kaplaner and Oncel Ozgul and Fikri San Koktas},
  year = {2026},
  eprint = {2612.08475},
  archivePrefix = {arXiv},
  primaryClass = {cs.SD},
  doi = {10.48550/arXiv.2612.08475},
  url = {https://arxiv.org/abs/2612.08475}
}
```
